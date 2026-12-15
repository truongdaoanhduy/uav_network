"""Small, opt-in train-loop W&B adapter. Does not alter learner numerical flow."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from baselines_clean.v419_wandb_three_sections import (
    ThreeSectionWandb,TRAIN_DIAGNOSTICS,training_point,
)


class V419WandbTrainingHook:
    def __init__(self,args:Any,*,seed:int,start_step:int,device:torch.device):
        self.reporter=None
        self.sums={}
        self.counts={}
        if not bool(getattr(args,'wandb_online',False)):
            return
        from scripts.v419_wandb_three_sections import local_phase_data
        root=Path(args.checkpoint_dir)
        self.reporter=ThreeSectionWandb(root,project=str(args.wandb_project),
            entity=args.wandb_entity,algo=str(args.algo),seed=int(seed),
            mode=str(args.wandb_mode),training_resume_step=int(start_step))
        old=root/'fig10_training_windows.jsonl'
        if old.exists():
            for p in local_phase_data(root,phase='training')['training']:
                self.reporter.emit_training(p)
        self.sums={k:torch.zeros((),device=device,dtype=torch.float32)
                   for k in TRAIN_DIAGNOSTICS}
        self.counts={k:0 for k in self.sums}

    def update(self,learner_metrics:dict)->None:
        for key,total in self.sums.items():
            v=learner_metrics.get(key)
            if isinstance(v,torch.Tensor):
                total.add_(v.detach().to(torch.float32))
                self.counts[key]+=1

    def extra_tensors(self)->list[torch.Tensor]:
        return [total/float(max(1,self.counts[key]))
                for key,total in self.sums.items()]

    def finish_window(self,measured:list[float])->dict[str,float]:
        keys=list(self.sums)
        if len(measured)!=len(keys):
            raise ValueError('W&B diagnostic readout dimension mismatch')
        values={key:measured[i] for i,key in enumerate(keys) if self.counts[key]>0}
        for key,total in self.sums.items():
            total.zero_()
            self.counts[key]=0
        return values

    def publish_training(self,window:dict,*,step:int,critic:float,actor:float,
                         reward:float,sps:float,updates:int,diagnostics:dict):
        if self.reporter is None:return
        self.reporter.emit_training(training_point(window,step=step,
            critic_loss=critic,actor_loss=actor,step_reward=reward,
            sps=sps,updates=updates,extra=diagnostics))

    def close(self):
        if self.reporter is not None:
            self.reporter.close()
