#!/usr/bin/env python3
"""Optional V138 LOSSLESS optimizer metric journal for a canonical learner.

Captures actual learner.update return dictionaries, with transition and
optimizer call indices. Does not change any optimizer or action computations.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

class ForensicJournal:
    def __init__(self,path):
        self.path=Path(path)
        if self.path.exists():raise FileExistsError("refusing to overwrite optimizer forensic log")
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.writer=self.path.open("x",encoding="utf-8",buffering=1<<20)
        self.last_update=0
        self.row_count=0
    def capture(self,vector_step,envs,optimizer_step,metrics):
        step=int(vector_step);e=int(envs);u=int(optimizer_step)
        if step<=0 or e<=0 or u<=self.last_update:
            raise ValueError("optimizer journal call order/transition budget invalid")
        row={k:float(v) for k,v in metrics.items()}
        if not all(math.isfinite(x) for x in row.values()):
            raise FloatingPointError("non-finite optimizer forensic metric")
        payload={"vector_step":step,"true_transition_count":step*e,
                 "optimizer_step":u,"metrics":row}
        self.writer.write(json.dumps(payload,allow_nan=False,sort_keys=True)+"\n")
        self.last_update=u
        self.row_count+=1
    def flush(self):
        if not self.writer.closed:self.writer.flush()
    def close(self):
        if not self.writer.closed:self.writer.flush();self.writer.close()

class StepRewardJournal:
    """Optional lossless per-vector-step summary; never changes learning."""
    def __init__(self,path):
        self.path=Path(path)
        if self.path.exists():raise FileExistsError("reward journal already exists")
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.writer=self.path.open("x",encoding="utf-8",buffering=1<<20)
        self.count=0
    def capture(self,vector_step,envs,reward):
        import torch
        if int(vector_step)!=self.count+1:raise ValueError("non-monotonic or missing/duplicate vector step reward")
        r=reward.detach().float().reshape(-1)
        if r.numel()!=int(envs):raise ValueError("invalid number of reward rows")
        vec=torch.stack((r.sum(),r.square().sum(),r.min(),r.max(),(r<0).sum()))
        s,ss,lo,hi,neg=[float(x) for x in vec.cpu().tolist()]
        n=r.numel()
        row={"vector_step":int(vector_step),"true_transition_count":int(vector_step)*n,
             "num_envs":n,"reward_sum":s,"reward_sum_sq":ss,
             "reward_mean":s/n,"reward_std":max(0.0,ss/n-(s/n)**2)**0.5,
             "reward_min":lo,"reward_max":hi,"negative_reward_rows":int(neg)}
        if not all(math.isfinite(v) for v in (s,ss,lo,hi)):
            raise FloatingPointError("nonfinite reward journal")
        self.writer.write(json.dumps(row,allow_nan=False,sort_keys=True)+"\n")
        self.count=int(vector_step)
    def flush(self):
        if not self.writer.closed:self.writer.flush()
    def close(self):
        if not self.writer.closed:self.writer.flush();self.writer.close()
