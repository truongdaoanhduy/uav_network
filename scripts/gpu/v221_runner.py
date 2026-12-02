#!/usr/bin/env python3
"""V221 opt-in BMM MATD3 mask ablation and read-only alive-data profiler.
All changes local to this script process; canonical_continuous.py and original mission unchanged.
"""
import os,sys,runpy,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'scripts/gpu')]
mode=os.environ.get('V221_MODE','control')
if mode not in ('control','actor_alive_mask','preg'):
 raise ValueError(mode)
assert os.environ.get('UAV_V218_ACCEL_MODE','0')=='0'
assert os.environ.get('UAV_V215_DISK_MODE','0')=='0'
import torch
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3
from scripts.gpu.v221_alive_mask_bmm_matd3 import masked_update
from scripts.gpu.v213_ackermann_preg_ablation import AckermannPRegMATD3
original=IndependentBMMMATD3.update
if mode=='actor_alive_mask':IndependentBMMMATD3.update=masked_update
if mode=='preg':
 assert os.environ.get('V221_EXPLICIT_PREG_FLAG')=='1'
checkpoints={1,64,128,192,256,448,1024,2048,3488}
def wrap(class_):
 old=class_.update
 def profiled(self,batch):
  if self.updates+1 in checkpoints:
   alive=(batch['observation'][...,9]>0.5)
   data=dict(update=self.updates+1,mode=mode,mean_fraction_alive=float(alive.float().mean()),
    per_agent_alive_fraction=alive.float().mean(0).detach().cpu().tolist(),
    dead_rows=int((~alive).sum()),batch_rows=int(alive.numel()))
   with (Path(os.environ['V214_LOG_DIR'])/'v221_actor_alive_diagnostic.jsonl').open('a') as f:
    f.write(json.dumps(data)+'\n')
  return old(self,batch)
 class_.update=profiled
wrap(IndependentBMMMATD3)
if mode=='preg':wrap(AckermannPRegMATD3)
sys.argv[0]=str(ROOT/'scripts/gpu/v214_observe_runner.py')
runpy.run_path(str(ROOT/'scripts/gpu/v214_observe_runner.py'),run_name='__main__')
