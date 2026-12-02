#!/usr/bin/env python3
"""Matched V157 real CUDA K-step returns for physically equivalent action pairs.

Two worlds have byte-equal initial state and RNG seed. Only the first proposed
action changes; all subsequent 11 actions are EXACTLY identical. Compare 12
step reward, output trajectory and observations, not Critic Q itself.
"""
import json,hashlib,sys,os
from pathlib import Path
import torch,warp as wp
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v217_physics_three_stage import _world,_get,_advance
PAIRS={
 'disk_radial_exact_alias':((.8,.8),(1.,1.),45),
 'acceleration_exact_alias_initial':((.25,.25),(.5,.5),0),
 'small_action_valid_positive':((.05,.05),(.12,.12),0),
}
def main():
 os.environ['UAV_V215_DISK_MODE']='0'
 os.environ['UAV_V215_DISK_PENALTY_WEIGHT']='0'
 torch.set_float32_matmul_precision('highest')
 wp.init()
 assert torch.cuda.is_available()
 dev=torch.device('cuda:0');seed=44;worlds=16
 result={}
 for tag,(a,b,steps_before) in PAIRS.items():
  w1,w2=_world(seed,worlds),_world(seed,worlds)
  disc=torch.zeros((worlds,6),device=dev,dtype=torch.int32)
  gen=torch.Generator(device=dev).manual_seed(seed+1234)
  for _ in range(steps_before):
   cmd=(torch.rand((worlds,6,2),device=dev,generator=gen)*2.-1.).contiguous()
   _advance(w1,cmd,disc);_advance(w2,cmd,disc)
  assert torch.equal(_get(w1,'obs'),_get(w2,'obs'))
  assert torch.equal(_get(w1,'positions'),_get(w2,'positions'))
  history=[]
  rw1=torch.zeros(worlds,device=dev)
  rw2=torch.zeros(worlds,device=dev)
  for k in range(12):
   aa=torch.tensor(a,device=dev,dtype=torch.float32).reshape(1,1,2).expand(worlds,6,2).contiguous()
   bb=torch.tensor(b,device=dev,dtype=torch.float32).reshape(1,1,2).expand(worlds,6,2).contiguous()
   if k>0:
    # Same subsequent control for both worlds, independent of prior outputs
    aa=(torch.rand((worlds,6,2),device=dev,generator=gen,dtype=torch.float32)*2.-1.).contiguous()
    bb=aa
   _advance(w1,aa,disc);_advance(w2,bb,disc)
   r1=_get(w1,'reward');r2=_get(w2,'reward')
   rw1+= (.99**k)*r1
   rw2+= (.99**k)*r2
   record=dict(k=k,position_maxdiff=float((_get(w1,'positions')-_get(w2,'positions')).abs().max()),
               velocity_maxdiff=float((_get(w1,'velocities')-_get(w2,'velocities')).abs().max()),
               obs_maxdiff=float((_get(w1,'obs')-_get(w2,'obs')).abs().max()),
               mask_equal=bool(torch.equal(_get(w1,'mask'),_get(w2,'mask'))),
               reward_maxdiff=float((r1-r2).abs().max()))
   history.append(record)
  result[tag]=dict(initial_action_a=a,initial_action_b=b,steps_before=steps_before,
            horizon=12,discount=.99,
            discounted_return_abs_diff_max=float((rw1-rw2).abs().max()),
            discounted_return_abs_diff_mean=float((rw1-rw2).abs().mean()),
            records=history)
  print('V217_12STEP_GPU',tag,'ret_diff',result[tag]['discounted_return_abs_diff_max'],
          'max_position_diff',max(x['position_maxdiff'] for x in history),flush=True)
 for name in ('disk_radial_exact_alias','acceleration_exact_alias_initial'):
  d=result[name]
  assert d['discounted_return_abs_diff_max']==0
  assert all(x['position_maxdiff']==0 and x['obs_maxdiff']==0 and x['mask_equal'] for x in d['records'])
 assert result['small_action_valid_positive']['records'][0]['position_maxdiff']>.05
 p=Path('/workspace/v217_evidence/REAL_GPU_12STEP_MATCHED_ACTION_RETURN.json')
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(dict(seed=44,worlds=16,scenario='Frozen V157',gpu='RTX3060 real CUDA',
             effects='12 matched world steps; K-step discounted returns and observations',
             note='This proves 12-step sample equality for matched controls and RNG, not a 1000-step unbiased estimate of Q^pi.',
             results=result),indent=2)+'\n')
 print('V217_REAL_12STEP_MATCHED_RETURN_PASS',p)
if __name__=='__main__':main()
