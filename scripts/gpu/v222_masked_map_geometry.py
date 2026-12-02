#!/usr/bin/env python3
"""Real V157 Warp initial-state test: actor pre-tanh, saturation, physical disk projection fraction.
Independent of replay, not Val100. Per-coordinate threshold abs(action)>0.99.
"""
from pathlib import Path
import argparse,json,sys,torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import encode_actor_input_torch
from scripts.gpu.v174_checkpoint_pool_eval import ActorOnlyCheckpoint
from scripts.gpu.v211_observation_preprocess import transform
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--checkpoint',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args()
 wp.init()
 params=GPUWorldV80Params.from_yaml(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',envs=64,device='cuda:0',seed=44)
 with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(torch.device('cuda:0')))):
  world=WarpParallelMissionV80(params);world.guard()
 obs=encode_actor_input_torch(wp.to_torch(world.buffers['obs']),wp.to_torch(world.buffers['mask']).float()).float()
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 m=ActorOnlyCheckpoint.load(a.checkpoint,'matd3','cuda:0')
 obs=transform(obs,ck.get('v211_observation_transform','raw')).clone()
 obs[...,14:514]=0.0
 with torch.no_grad():
  z=torch.stack([m.actors[i](obs[:,i,:]) for i in range(6)],dim=1)
  act=z.tanh()
  radii=act.norm(dim=-1)
  disk=act/radii.clamp_min(1.).unsqueeze(-1)
  data=dict(checkpoint=str(a.checkpoint),seed=44,worlds=64,
     input_dim=553,real_Warp_V157_initial_obs=True,FP32=True,
     z_abs_mean=float(z.abs().mean()),saturation_per_coord099=float((act.abs()>.99).float().mean()),
     saturation_per_coord0999=float((act.abs()>.999).float().mean()),
     disk_outside_fraction=float((radii>1).float().mean()),
     mean_action_radius=float(radii.mean()),
     mean_projected_action_radius=float(disk.norm(dim=-1).mean()),
     mean_tanh_jac=float((1-act.square()).mean()),
     per_agent_disk_out=[float((radii[:,i]>1).float().mean()) for i in range(6)])
 a.output.parent.mkdir(parents=True,exist_ok=True)
 a.output.write_text(json.dumps(data,indent=2)+'\n')
 print('GEOMETRY_PASS',a.checkpoint.parent.parent.name,'sat',data['saturation_per_coord099'],'disk_out',data['disk_outside_fraction'])
if __name__=='__main__':main()
