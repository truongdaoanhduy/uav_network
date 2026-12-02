#!/usr/bin/env python3
"""V228 independent, GPU-verified first-observation checkpoint audit.
Eval restores SOP normalization explicitly; stock actor-only evaluator would not.
Diagnostic 64 initial worlds only; no trajectories, no Val100/Test1000.
"""
import sys,json,hashlib
from pathlib import Path
ROOT=Path('/workspace/uav_v227_tanh_diagnosis_20261203')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import torch,warp as wp
from scripts.gpu.v174_checkpoint_pool_eval import ActorOnlyCheckpoint
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import encode_actor_input_torch
from scripts.gpu.v211_observation_preprocess import transform
OUT=Path('/workspace/v228_tanh_gpu_trials')
def main():
 wp.init()
 params=GPUWorldV80Params.from_yaml(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',envs=64,device='cuda:0',seed=44)
 with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(torch.device('cuda:0')))):
  world=WarpParallelMissionV80(params)
  world.guard()
 raw=encode_actor_input_torch(wp.to_torch(world.buffers['obs']),wp.to_torch(world.buffers['mask']).float()).float()
 assert tuple(raw.shape)==(64,6,553) and raw.device.type=='cuda'
 paths={
 'raw':OUT/'raw_E256_R65536_T240/actors/actor_step00000200.pt',
 'reference_center':OUT/'reference_center_E256_R65536_T240/actors/actor_step00000200.pt',
 'sop_td3_plus':OUT/'sop_td3_plus_E256_R65536_T240/actors/actor_step00000200.pt',
 'preg':OUT/'preg_ackermann_E256_R65536_T240/actors/actor_step00000200.pt',
 'actor_sgd':OUT/'actor_sgd_E256_R65536_T240/actors/actor_step00000200.pt',
 'raw_t1000':OUT/'raw_E256_R65536_T1000/actors/actor_step00001000.pt',
 'sop_td3_plus_t1000':OUT/'sop_td3_plus_E256_R65536_T1000/actors/actor_step00001000.pt',
 'preg_t1000':OUT/'preg_ackermann_E256_R65536_T1000/actors/actor_step00001000.pt',
 }
 report=dict(type='first_obs_only_no_ValTest',gpu_name=torch.cuda.get_device_name(0),worlds=64,seed=44,recovery_warning='SOP requires special handling: stock policy_actions() is wrong for SOP checkpoint',cases={})
 for label,path in paths.items():
  if not path.exists():
   report['cases'][label]={'missing_checkpoint':True}
   continue
  ckpt=torch.load(path,map_location='cpu',weights_only=True)
  mode=ckpt.get('v211_observation_transform','raw')
  model=ActorOnlyCheckpoint.load(path,'matd3','cuda:0')
  inp=transform(raw,mode)
  with torch.no_grad():
   z=torch.stack([actor(inp[:,i]) for i,actor in enumerate(model.actors)],dim=1)
   a0=torch.tanh(z)
   z1=z/z.abs().mean(-1,keepdim=True).clamp_min(1.) if label.startswith('sop_td3_plus') else z
   a=torch.tanh(z1)
   assert z1.dtype==torch.float32 and z1.shape==(64,6,2)
   row=dict(original_observation_transform=mode,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
   raw_logit_abs_mean=float(z.abs().mean()),effective_logit_abs_mean=float(z1.abs().mean()),
   raw_sat099=float((a0.abs()>.99).float().mean()),effective_sat099=float((a.abs()>.99).float().mean()),
   raw_action_abs_mean=float(a0.abs().mean()),effective_action_abs_mean=float(a.abs().mean()),
   tanh_derivative_actual=float((1-a.square()).mean()),
   applied_sop=(label.startswith('sop_td3_plus')),
   action_discrepancy_if_using_unmodified_stock_eval=float((a0-a).abs().mean()))
  report['cases'][label]=row
  print('EVAL64',label,'raw_sat',row['raw_sat099'],'actual_sat',row['effective_sat099'],'action_delta_stock_eval',row['action_discrepancy_if_using_unmodified_stock_eval'],flush=True)
 path=OUT/'v228_verified_checkpoint_firstobs_gpu.json'
 path.write_text(json.dumps(report,indent=2)+'\n')
 print('WROTE',path)
if __name__=='__main__':main()
