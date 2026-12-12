import json, math, time
from pathlib import Path
import torch, warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288

SCENE=Path('research/zhang_xue/configs/scenario_v292_zhang_amax10_vmax50_confirm95.yaml')
DEVICE='cuda:0'; NUM=128; S=50
results={}
for mode in ('east','diagonal','random','waypoint_stripes'):
 p=GPUWorldV80Params.from_yaml(SCENE,envs=NUM,device=DEVICE,seed=44,zhang_force_action=True,zhang_reward_no_shield=True,emit_pooled_observation=False,scenario_overrides=['w_loc_team=0','exploration_reward_mode=ds_ignorance','enable_peer_dissemination=true','enable_data_mule_forwarding=true'])
 w=WarpParallelMissionV288(p)
 pos=wp.to_torch(w.buffers['positions'])[:,:6,:2]
 vel=wp.to_torch(w.buffers['velocities'])[:,:6,:2]
 battery=wp.to_torch(w.buffers['battery'])
 initial=pos.clone();prev=pos.clone()
 dest=torch.full((NUM,6),2,dtype=torch.int32,device=DEVICE) # explicit SILENT
 random_generator=torch.Generator(device=DEVICE).manual_seed(1234)
 running_path=torch.zeros((NUM,6),device=DEVICE)
 ever_cross_x=torch.zeros((NUM,6),device=DEVICE,dtype=torch.bool)
 ever_out=torch.zeros((NUM,6),device=DEVICE,dtype=torch.bool)
 first_cross_x=torch.full((NUM,6),-1,device=DEVICE,dtype=torch.int32)
 for t in range(S):
  act=torch.zeros((NUM,6,2),dtype=torch.float32,device=DEVICE)
  if mode=='east':act[:,:,0]=1.
  elif mode=='diagonal':act[:,:,:]=1/math.sqrt(2)
  elif mode=='random':act=torch.rand((NUM,6,2),generator=random_generator,device=DEVICE)*2-1
  elif mode=='waypoint_stripes':
   targets=torch.zeros_like(pos)
   targets[:,:,0]=925.
   targets[:,:,1]=(torch.arange(6,device=DEVICE)+0.5)*150.
   d=targets-pos
   distance=d.norm(dim=-1,keepdim=True).clamp_min(1e-4)
   des_speed=torch.minimum(torch.full_like(distance,50.),torch.sqrt(2.*p.a_max_mps2*distance))
   v_des=(d/distance)*des_speed
   act=torch.clamp((v_des-vel)/p.a_max_mps2,-1.,1.)
   act=act/act.norm(dim=-1,keepdim=True).clamp_min(1.)
  w.step(wp.from_torch(act),wp.from_torch(dest))
  d=(pos-prev).norm(dim=-1)
  running_path+=d
  ever_out |= ((pos[:,:,0]<0)|(pos[:,:,0]>1000)|(pos[:,:,1]<0)|(pos[:,:,1]>1000))
  crossed=pos[:,:,0]>=1000
  first_cross_x=torch.where(crossed & (first_cross_x<0),torch.full_like(first_cross_x,t+1),first_cross_x)
  ever_cross_x |= crossed
  prev=pos.clone()
 led=wp.to_torch(w.network.state.ledger_gen)
 local=torch.stack([led[:,u,u,:]>=0 for u in range(6)],dim=1)
 union=local.any(dim=1)
 pnow=pos.detach().cpu();pn0=initial.detach().cpu(); bat=battery.detach().cpu()
 results[mode]={
  'n_envs':NUM,'steps':S,'dt_s':p.dt_s,'vmax_mps':p.v_max_mps,'energy_reserve_j_per_tick':w.full_step_reserve_j,
  'mean_path_length_per_drone_m':round(running_path.mean().item(),2),
  'max_path_length_per_drone_m':round(running_path.max().item(),2),
  'mean_straight_line_displacement_m':round((pos-initial).norm(dim=-1).mean().item(),2),
  'fraction_uavs_ever_x_ge_1000':round(ever_cross_x.float().mean().item(),5),
  'first_x_1000_min_step':int(first_cross_x[first_cross_x>0].min().item()) if (first_cross_x>0).any() else None,
  'first_x_1000_median_step':float(first_cross_x[first_cross_x>0].float().median().item()) if (first_cross_x>0).any() else None,
  'fraction_uavs_ever_out_of_map':round(ever_out.float().mean().item(),5),
  'fraction_uavs_out_of_map_at_step50':round(((pos[:,:,0]<0)|(pos[:,:,0]>1000)|(pos[:,:,1]<0)|(pos[:,:,1]>1000)).float().mean().item(),5),
  'unique_observed_cells_mean':round(union.sum(dim=1).float().mean().item(),2),
  'unique_observed_cells_min':int(union.sum(dim=1).min().item()),
  'unique_observed_cells_max':int(union.sum(dim=1).max().item()),
  'fraction_of_map_observed_mean':round(union.sum(dim=1).float().mean().item()/400,5),
  'battery_remaining_mean_j':round(bat.mean().item(),1),
  'battery_remaining_min_j':round(bat.min().item(),1),
  'end_x_mean_m':round(pnow[:,:,0].mean().item(),1),
  'end_y_mean_m':round(pnow[:,:,1].mean().item(),1),
  'initial_x_mean_m':round(pn0[:,:,0].mean().item(),1),
  'initial_y_mean_m':round(pn0[:,:,1].mean().item(),1),
 }
 print('RESULT',mode,json.dumps(results[mode],ensure_ascii=False),flush=True)
with open('/workspace/v292_horizon50_probe.json','w') as f:json.dump(results,f,indent=2)
print('COMPLETE',flush=True)
