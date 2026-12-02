#!/usr/bin/env python3
"""V229 pure Adam epsilon hyperparameter pilot. No actor/critic/loss/physics edits.
Opt-in *not canonical fixed-reference epsilon*; same optimizer class, lr, and architecture.
"""
import sys,os,runpy
from pathlib import Path
R=Path('/workspace/uav_v227_tanh_diagnosis_20261203')
sys.path[:0]=[str(R),str(R/'research/zhang_xue/src')]
import torch
import scripts.gpu.v199_independent_bmm as bmm
# The imported V228 read-only wrapper owns the single small-replay opt-in.
import importlib.util
spec=importlib.util.spec_from_file_location('v228layers','/workspace/v228_gpu8_fp32_layerwise_entrypoint.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
_eps=float(os.environ['V229_ACTOR_ADAM_EPS'])
assert _eps in (.001,.01)
_old_init=bmm.IndependentBMMMATD3.__init__
def make_with_eps(self,*args,**kwargs):
 _old_init(self,*args,**kwargs)
 for opt in self.actor_opts:
  assert isinstance(opt,torch.optim.Adam)
  for group in opt.param_groups:
   assert group['eps']==1e-8
   group['eps']=_eps
  opt.defaults['eps']=_eps
  assert all(g['eps']==_eps for g in opt.param_groups) and opt.defaults['eps']==_eps
bmm.IndependentBMMMATD3.__init__=make_with_eps
if __name__=='__main__':
 sys.argv[0]=str(R/'scripts/gpu/run_v151_episode_rollout.py')
 runpy.run_path(str(R/'scripts/gpu/run_v151_episode_rollout.py'),run_name='__main__')
