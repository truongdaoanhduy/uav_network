#!/usr/bin/env python3
"""V221 OPT-IN actor Adam epsilon / AdamW weight decay interventions, strict original learner source frozen."""
import os,sys,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'scripts/gpu')]
kind=os.environ['V221_ACTOR_OPT']
assert kind in ('adam_eps001','adamw_wd01'),kind
import torch
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3
parent_init=IndependentBMMMATD3.__init__
def new_init(self,*args,**kwargs):
 parent_init(self,*args,**kwargs)
 lr=self.config.matd3.learning_rate
 assert abs(float(lr)-.0003)<1e-12
 if kind=='adam_eps001':
  self.actor_opts=[torch.optim.Adam(a.parameters(),lr=lr,eps=.01) for a in self.actors]
 else:
  self.actor_opts=[torch.optim.AdamW(a.parameters(),lr=lr,weight_decay=.01) for a in self.actors]
IndependentBMMMATD3.__init__=new_init
sys.argv[0]=str(ROOT/'scripts/gpu/v214_observe_runner.py')
runpy.run_path(str(ROOT/'scripts/gpu/v214_observe_runner.py'),run_name='__main__')
