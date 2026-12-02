#!/usr/bin/env python3
"""Opt-in real V157 causal ablations: remove ONE replay reward component, or mask 500 map features.
The original V157 physics, reward ledger and original MATD3/MASAC code are untouched.
"""
from __future__ import annotations
import json,os,sys,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'scripts/gpu')]
mode=os.environ['V222_MODE']
mapping={'drop_firstvisit':0,'drop_delivery':1,'drop_shield_penalty':5}
if mode not in ('control','obs_map_zero',*mapping):raise ValueError(mode)
assert os.environ.get('UAV_V218_ACCEL_MODE','0')=='0'
assert os.environ.get('UAV_V215_DISK_MODE','0')=='0'
import torch,warp as wp
from scripts.gpu import v211_observation_preprocess as obs_pre
if mode=='obs_map_zero':
 original_transform=obs_pre.transform
 def mapless(obs,t):
  out=original_transform(obs,t).clone()
  assert out.shape[-1]==553
  out[...,14:514]=0.0
  return out
 obs_pre.transform=mapless
if mode in mapping:
 import replay_v84
 original_store=replay_v84.store_transitions
 tally={'calls':0}
 def store_replace(replay,old,state,action,rew,nextobs,nextstate,term,world,params,
                   learner_device,action_mode,lam,*,return_details=False):
  assert action_mode=='raw'
  tally['calls']+=1
  comps=wp.to_torch(world.buffers['reward_components']).to(learner_device,dtype=torch.float32)
  assert comps.shape[-1]==8 and rew.shape[0]==comps.shape[0]
  component=comps[:,mapping[mode]]
  new_rew=rew-component
  if tally['calls'] in (1,64,128,200,240):
   with (Path(os.environ['V214_LOG_DIR'])/'v222_reward_component_diagnosis.jsonl').open('a') as f:
    f.write(json.dumps(dict(vector_step=tally['calls'],mode=mode,component_index=mapping[mode],
     original_reward_mean=float(rew.float().mean()),removed_component_mean=float(component.mean()),
     learner_reward_mean=float(new_rew.mean()),component_nonzero_fraction=float((component.abs()>1e-7).float().mean())))+'\n')
  return original_store(replay,old,state,action,new_rew,nextobs,nextstate,term,
      world,params,learner_device,action_mode,lam,return_details=return_details)
 replay_v84.store_transitions=store_replace
sys.argv[0]=str(ROOT/'scripts/gpu/v214_observe_runner.py')
runpy.run_path(str(ROOT/'scripts/gpu/v214_observe_runner.py'),run_name='__main__')
