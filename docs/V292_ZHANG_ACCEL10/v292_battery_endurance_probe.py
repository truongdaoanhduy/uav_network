"""Real Warp GPU battery-life controlled-mode probe, not trained MATD3."""
import json,sys,time,math
from pathlib import Path
import torch,warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288

mode=sys.argv[1];DEVICE='cuda:0';E=8;MAX=1999
SCENE=Path('research/zhang_xue/configs/scenario_v292_zhang_amax10_vmax50_confirm95.yaml')
overrides=['w_loc_team=0','exploration_reward_mode=ds_ignorance','enable_peer_dissemination=true','enable_data_mule_forwarding=true','safety_horizon_s=1999']
p=GPUWorldV80Params.from_yaml(SCENE,envs=E,device=DEVICE,seed=44,zhang_force_action=True,zhang_reward_no_shield=True,emit_pooled_observation=False,scenario_overrides=overrides)
print('PROBE_SETUP',mode,'horizon',p.horizon,'initial_J',p.e_max_j,'dt',p.dt_s,'vmax',p.v_max_mps,flush=True)
assert p.horizon==1999 and p.e_max_j==220000
w=WarpParallelMissionV288(p)
bat=wp.to_torch(w.buffers['battery']);vel=wp.to_torch(w.buffers['velocities'])[:,:6,:2]
initial=bat.clone()
first_depleted=torch.full((E,6),-1,dtype=torch.int32,device=DEVICE)
dest=torch.full((E,6),2,dtype=torch.int32,device=DEVICE)
random_gen=torch.Generator(device=DEVICE).manual_seed(1234)
start=time.monotonic(); snapshots={}
for t in range(MAX):
 a=torch.zeros((E,6,2),device=DEVICE,dtype=torch.float32)
 if mode=='max50':a[:,:,0]=1.
 elif mode=='random':a=torch.rand((E,6,2),generator=random_gen,device=DEVICE)*2-1
 elif mode.startswith('cruise'):
  target=float(mode.replace('cruise',''))
  a[:,:,0]=((target-vel[:,:,0])/p.a_max_mps2).clamp(-1.0,1.0)
 elif mode=='hover':pass
 else:raise ValueError(mode)
 w.step(wp.from_torch(a),wp.from_torch(dest))
 first_depleted=torch.where((bat<=0)&(first_depleted<0),torch.full_like(first_depleted,t+1),first_depleted)
 if (t+1) in (50,100,150,200,500,1000,1200,1400,1600,1800):
  snapshots[str(t+1)]={'mean_battery_j':round(bat.mean().item(),2),'min_battery_j':round(bat.min().item(),2),'mean_speed_mps':round(vel.norm(dim=-1).mean().item(),2),'n_depleted':int((bat<=0).sum().item())}
 if (t+1)%200==0:
  print('PROGRESS',mode,'t',t+1,'mean_remaining',round(bat.mean().item(),1),'depleted',int((bat<=0).sum().item()),flush=True)
 if int((bat<=0).sum().item())==E*6:
  break
x=first_depleted.cpu().reshape(-1)
positive=x[x>0].float()
result={'mode':mode,'envs':E,'uavs':E*6,'seed':44,'simulator':'WarpParallelMissionV288 V292 YAML, extended-horizon battery test',
 'original_scenario_horizon':1000,'probe_horizon':p.horizon,'dt_s':p.dt_s,'initial_energy_per_uav_j':p.e_max_j,
 'full_tick_reserve_j':w.full_step_reserve_j,
 'network_action':'SILENT','vmax_mps':p.v_max_mps,'max_accel_mps2':p.a_max_mps2,
 'stopped_after_steps':t+1,'ended_by_depletion':bool((bat<=0).all().item()),
 'depletion_step_min':int(positive.min().item()) if len(positive) else None,
 'depletion_step_median':float(positive.median().item()) if len(positive) else None,
 'depletion_step_max':int(positive.max().item()) if len(positive) else None,
 'remaining_j_mean_at_end':round(bat.mean().item(),2),'snapshots':snapshots,
 'wall_seconds':round(time.monotonic()-start,2)}
open('/workspace/v292_battery_'+mode+'.json','w').write(json.dumps(result,indent=2))
print('RESULT',json.dumps(result),flush=True)
