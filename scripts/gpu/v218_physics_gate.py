#!/usr/bin/env python3
"""Matched original CUDA Warp physics: original vs acceleration semantics, NO safety bypass."""
from __future__ import annotations
import hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import numpy as np,torch,warp as wp
from scripts.gpu.v217_physics_three_stage import _world,_get,_advance
SHA_ALGO="b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"
SHA_ENV="8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530"
A=(.25,.25);B=(.5,.5)
def new_vec(pt,worlds,device):
 return torch.tensor(pt,device=device,dtype=torch.float32).reshape(1,1,2).expand(worlds,6,2).contiguous()
def pair(mode,steps=0,followup=0,worlds=16,seed=44):
 os.environ['UAV_V218_ACCEL_MODE']=str(mode)
 os.environ['UAV_V215_DISK_MODE']='0'
 os.environ['UAV_V215_DISK_PENALTY_WEIGHT']='0'
 left,right=_world(seed,worlds),_world(seed,worlds)
 device=torch.device('cuda:0');disc=torch.zeros((worlds,6),device=device,dtype=torch.int32)
 gen=torch.Generator(device=device).manual_seed(137+seed)
 for _ in range(steps):
  cmd=(torch.rand((worlds,6,2),device=device,generator=gen)*2-1).contiguous()
  _advance(left,cmd,disc);_advance(right,cmd,disc)
 assert torch.equal(_get(left,'positions'),_get(right,'positions'))
 prev=_get(left,'velocities')
 _advance(left,new_vec(A,worlds,device),disc)
 _advance(right,new_vec(B,worlds,device),disc)
 ca,cb=_get(left,'candidates'),_get(right,'candidates')
 va,vb=_get(left,'v_safe'),_get(right,'v_safe')
 pa,pb=_get(left,'positions'),_get(right,'positions')
 candidate_norm=torch.linalg.vector_norm(ca-cb,dim=-1)
 shield_norm=torch.linalg.vector_norm(va-vb,dim=-1)
 retdiff=( _get(left,'reward')-_get(right,'reward')).abs()
 report=dict(mode=mode,presteps=steps,worlds=worlds,
  old_speed_mean=float(torch.linalg.vector_norm(prev,dim=-1).mean()),
  cand_diff_mean=float(candidate_norm.mean()),
  cand_diff_max=float(candidate_norm.max()),
  cand_alias_fraction_tol1e5=float((candidate_norm<1e-5).float().mean()),
  safe_diff_mean=float(shield_norm.mean()),
  safe_alias_fraction_tol1e5=float((shield_norm<1e-5).float().mean()),
  shield_only_alias_fraction=float(((candidate_norm>1e-3)&(shield_norm<1e-5)).float().mean()),
  max_candidate_speed=float(torch.linalg.vector_norm(ca,dim=-1).max()),
  max_candidate_delta_velocity=float(torch.linalg.vector_norm(ca-prev,dim=-1).max()),
  max_reward_abs_diff=float(retdiff.max()),
  pos_diff_mean=float(torch.linalg.vector_norm(pa-pb,dim=-1).mean()),
  gpu=str(torch.cuda.get_device_name(0)))
 # Identical follow-up action-sequence, not on-policy rollout
 lsum=_get(left,'reward').clone()
 rsum=_get(right,'reward').clone()
 max_pos=float((pa-pb).abs().max())
 for t in range(followup):
  cmd=(torch.rand((worlds,6,2),device=device,generator=gen)*2-1).contiguous()
  _advance(left,cmd,disc);_advance(right,cmd,disc)
  lsum=lsum+(.99**(t+1))*_get(left,'reward')
  rsum=rsum+(.99**(t+1))*_get(right,'reward')
  max_pos=max(max_pos,float((_get(left,'positions')-_get(right,'positions')).abs().max()))
 report['matched_followup_steps']=followup
 report['discounted_return_abs_diff_max']=float((lsum-rsum).abs().max())
 report['max_position_diff_any_timestep']=max_pos
 return report
def main():
 wp.init()
 assert torch.cuda.is_available()
 torch.set_float32_matmul_precision('highest')
 assert hashlib.sha256((ROOT/'uav_network/algorithms/baselines/canonical_continuous.py').read_bytes()).hexdigest()==SHA_ALGO
 assert hashlib.sha256((ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml').read_bytes()).hexdigest()==SHA_ENV
 result=[]
 for mode in [0,1,2]:
  for steps in [0,10,45]:
   case=pair(mode,steps,followup=11 if steps==0 else 0)
   result.append(case)
   print("V218_REAL_WARP",json.dumps(case),flush=True)
 z={(x['mode'],x['presteps']):x for x in result}
 assert z[(0,0)]['cand_diff_max']<1e-5,"Control must reproduce V217 acceleration alias"
 assert z[(0,0)]['discounted_return_abs_diff_max']==0.0
 assert z[(1,0)]['cand_diff_mean']>1.2
 assert z[(2,0)]['cand_diff_mean']>1.2
 for r in result:
  assert r['max_candidate_speed']<=15.001,r
  assert r['max_candidate_delta_velocity']<=5.001,r
 p=Path('/workspace/v218_evidence/REAL_GPU_ACCEL_WARP_PHYSICS_16W.json')
 p.parent.mkdir(exist_ok=True)
 p.write_text(json.dumps(dict(device=torch.cuda.get_device_name(0),seed=44,
   real_cuda=True,validation_scenario_sha=SHA_ENV,algorithm_sha=SHA_ALGO,
   action_pair=[A,B],results=result,comments=[
   'Old 0-mode is unchanged V157; new V218 modes are environment MDP ablations',
   'Candidate-stage alias reduced; true shield-stage alias must be measured separately',
   'A 12-step matched return is not Qpi for every state, and area ratio is not measured actor alias frequency'
 ]),indent=2)+'\n')
 print('V218_PHYSICS_GATE_PASS',str(p))
if __name__=="__main__":main()
