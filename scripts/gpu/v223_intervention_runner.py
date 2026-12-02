#!/usr/bin/env python3
"""V223: only opt-in learner reward shaping. Original V157 physics and strict vanilla learners untouched.
Options: command_l2 or executed_accel_l2. Both change the MDP reward seen by critic,
thus NOT the original V157 baseline. Uses existing mission's executed accepted v_safe.
"""
from __future__ import annotations
import os,sys,json,runpy,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in (str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'scripts/gpu')):
 if p not in sys.path:sys.path.insert(0,p)
kind=os.environ.get('V223_COST_KIND','none')
weight=float(os.environ.get('V223_COST_LAMBDA','0.'))
if kind not in ('none','command_l2','executed_accel_l2') or not math.isfinite(weight) or not(0<=weight<=100):
 raise ValueError((kind,weight))
if bool(weight)!=(kind!='none'):raise ValueError('Reward shaping mode/weight inconsistent')
if os.environ.get('UAV_V218_ACCEL_MODE','0')!='0' or os.environ.get('UAV_V215_DISK_MODE','0')!='0':
 raise ValueError('V223 scenario penalty MUST NOT combine acceleration-space or other proposed methods')
if kind!='none':
 import torch,warp as wp
 import replay_v84
 original_store=replay_v84.store_transitions
 stats={'calls':0}
 def store_with_cost(replay,old,state,action,rew,nextobs,nextstate,term,world,params,
                     learner_device,mode,lam,*,return_details=False):
  if mode!='raw':raise ValueError('Only RAW actor commands in replay')
  stats['calls']+=1
  x=torch.as_tensor(action.continuous,device=learner_device,dtype=torch.float32)
  assert x.ndim==3 and x.shape[1:]==(6,2)
  active=(old[...,9]>.5).to(dtype=x.dtype)
  if kind=='command_l2':
   squared=x.square().sum(-1)
  else:
   assert abs(float(params.a_max_mps2)-5.)<1e-7
   safe=wp.to_torch(world.buffers['v_safe']).to(learner_device,dtype=torch.float32)
   previous=old[...,2:4].to(learner_device,dtype=torch.float32)*float(params.v_max_mps)
   squared=((safe-previous)/float(params.a_max_mps2)).square().sum(-1)
   assert torch.isfinite(squared).all()
   # Physical accepted acceleration per 1 second; rounding tolerance for kernel projections.
   if torch.any((squared*active)>1.002):
    raise ValueError('Acceleration outside verified 5m/s² limit')
  cost=(squared*active).sum(-1)/active.sum(-1).clamp_min(1.)
  new_reward=rew-weight*cost
  if stats['calls'] in (1,64,100,128,160,200,240,500,900,1000):
   with (Path(os.environ['V214_LOG_DIR'])/'v223_cost_exact_trace.jsonl').open('a') as f:
    f.write(json.dumps(dict(step=stats['calls'],kind=kind,weight=weight,
       original_reward_mean=float(rew.mean()),mean_l2_cost=float(cost.mean()),
       mean_learning_reward=float(new_reward.mean()),active_fraction=float(active.mean()),
       mean_action_l2=float(x.square().sum(-1).mean())))+'\n')
  return original_store(replay,old,state,action,new_reward,nextobs,nextstate,term,
      world,params,learner_device,mode,lam,return_details=return_details)
 replay_v84.store_transitions=store_with_cost
# Read-only V223 geometry probe at exactly the same V214 post-update checkpoints.
# Does not .backward(), .step(), sample replay, or change gradients/optimizer params.
if os.environ.get('V223_GEOMETRY_PROBE','1')=='1':
 from scripts.gpu import v214_readonly_probe as v214
 from scripts.gpu.v223_critic_geometry import diagnostics
 original_gradient_probe=v214.critic_action_probe
 def extended_gradient_probe(learner,batch):
  row=original_gradient_probe(learner,batch)
  geom=diagnostics(learner,batch,num=8)
  with (Path(os.environ['V214_LOG_DIR'])/'v223_state_action_gradient_geometry.jsonl').open('a') as f:
   f.write(json.dumps(geom)+'\n')
  return row
 v214.critic_action_probe=extended_gradient_probe
sys.argv[0]=str(ROOT/'scripts/gpu/v214_observe_runner.py')
runpy.run_path(str(ROOT/'scripts/gpu/v214_observe_runner.py'),run_name='__main__')
