#!/usr/bin/env python3
"""V229 mechanistic ablation ONLY; not a canonical MATD3 baseline.
Original learner and scenario remain byte-identical. Post-training probes retained.
Causal tests: randomly initialized critic frozen, reward zero, both together,
actor optimizer frozen (negative control).
"""
from pathlib import Path
import os,sys,runpy,importlib.util
ROOT=Path('/workspace/uav_v227_tanh_diagnosis_20261203')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import torch
spec=importlib.util.spec_from_file_location('v228_layerwise','/workspace/v228_gpu8_fp32_layerwise_entrypoint.py')
v228=importlib.util.module_from_spec(spec);spec.loader.exec_module(v228)
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3
MODE=os.environ.get('V229_ABLATION','')
assert MODE in ('critic_frozen','reward_zero','critic_frozen_reward_zero','actor_frozen')
old=IndependentBMMMATD3.update
def update_ablation(self,batch):
 if not getattr(self,'_v229_initialized',False):
  if MODE in ('critic_frozen','critic_frozen_reward_zero'):
   for opt in self.critic_opts: opt.step=lambda *args,**kwargs:None
  if MODE=='actor_frozen':
   for opt in self.actor_opts: opt.step=lambda *args,**kwargs:None
  self._v229_initialized=True
 if MODE in ('reward_zero','critic_frozen_reward_zero'):
  modified=dict(batch)
  modified['reward']=torch.zeros_like(batch['reward'])
 else:
  modified=batch
 return old(self,modified)
IndependentBMMMATD3.update=update_ablation
if __name__=='__main__':
 sys.argv[0]=str(ROOT/'scripts/gpu/run_v151_episode_rollout.py')
 runpy.run_path(str(ROOT/'scripts/gpu/run_v151_episode_rollout.py'),run_name='__main__')
