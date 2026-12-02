#!/usr/bin/env python3
"""Experimental frozen-source V157 run with final Actor layer init ablation (not vanilla).
Init changed only in experimental class; controls original. Keep RNG stream controlled.
"""
import os,sys,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'scripts/gpu')]
mode=os.environ['V221_INIT_VARIANT']
if mode not in ('small_ddpg','orthogonal_small'):
 raise ValueError(mode)
import torch
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3
orig_init=IndependentBMMMATD3.__init__
def init(self,*args,**kwargs):
 orig_init(self,*args,**kwargs)
 # Save/restore host/device torch RNG state to avoid changing exploration randomness.
 dev=self.device.index or 0
 with torch.random.fork_rng(devices=[dev]):
  for actor in self.actors:
   layer=actor[-1]
   assert isinstance(layer,torch.nn.Linear) and layer.out_features==2
   with torch.no_grad():
    if mode=='small_ddpg':
     torch.nn.init.uniform_(layer.weight,-.003,.003)
     torch.nn.init.uniform_(layer.bias,-.003,.003)
    else:
     torch.nn.init.orthogonal_(layer.weight,gain=.01)
     torch.nn.init.zeros_(layer.bias)
 self.target_actors.load_state_dict(self.actors.state_dict())
IndependentBMMMATD3.__init__=init
sys.argv[0]=str(ROOT/'scripts/gpu/v214_observe_runner.py')
runpy.run_path(str(ROOT/'scripts/gpu/v214_observe_runner.py'),run_name='__main__')
