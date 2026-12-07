import argparse,json,time,sys,hashlib
from pathlib import Path
import numpy as np
import torch,warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288
from zhang_xue.gpu.state_v67 import UAVNETSIM_NOISE_W,UAVNETSIM_TX_POWER_W,UAVNETSIM_SNR_TH_LIN
ROOT=Path(__file__).resolve().parents[2]
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml'

def run(mode,envs,steps,motion_mode,seed=44,variant='v298'):
 p=GPUWorldV80Params.from_yaml(SCENARIO,envs=envs,device='cuda:0',seed=seed,cw_inclusive_upper=0,
       enable_strongest_capture=True,zhang_force_action=True,zhang_reward_no_shield=True,
       scenario_overrides=('w_loc_team=0.0','exploration_reward_mode=ds_ignorance','enable_peer_dissemination=true','enable_data_mule_forwarding=true'),
       **{k:v for k,v in {
           'v298': {},
           'queue200_only': {'queue_capacity':200},
           'sinr_weighted_only': {'overlap_weighted_sinr_optin':True},
           'ack_wait_only': {'decouple_wait_ack':True},
           'hello_jitter_only': {'upstream_hello_jitter':True},
           'v309': {'queue_capacity':200,'data_frame_profile':'uavnetsim_plus_ds_app',
                    'upstream_hello_jitter':True,'overlap_weighted_sinr_optin':True,
                    'decouple_wait_ack':True},
           'v311': __import__('scripts.gpu.v311_uavnetsim_single_source',
                             fromlist=['apply_v311_source_defaults']).apply_v311_source_defaults(),
       }[variant].items() if k not in ('cw_inclusive_upper','enable_strongest_capture')})
 if variant=='v309':
  from scripts.gpu.v309_uavnetsim_borrowed_contract import verify_v309_borrowed_core
  assert verify_v309_borrowed_core(ROOT,p)['commit']=='c2703f24eb58cdb557a5f67ded5c7b0368a964ed'
 if variant=='v311':
  from scripts.gpu.v311_uavnetsim_single_source import verify_v311_single_source
  assert verify_v311_single_source(ROOT,p)['result']=='PASS_SOURCE_BOUND'
 w=WarpParallelMissionV288(p)
 w.network.dims.enable_pdr_audit=1
 assert w.obstacle_model_id==4 and w.network.dims.cw_inclusive_upper==0 and w.network.dims.enable_strongest_capture==1
 m=wp.to_torch(w.buffers['mask'])
 motion=wp.zeros((envs,6,2),dtype=wp.float32,device='cuda:0')
 destinations=torch.tensor([[350.,350.],[650.,250.],[850.,500.],
                            [350.,800.],[700.,800.],[900.,900.]],dtype=torch.float32,device='cuda:0').unsqueeze(0)
 positions=wp.to_torch(w.buffers['positions'])
 velocities=wp.to_torch(w.buffers['velocities'])
 total={1:torch.zeros((),dtype=torch.int64,device='cuda:0'),2:torch.zeros((),dtype=torch.int64,device='cuda:0')}
 starts=time.perf_counter()
 for t in range(steps):
  if mode=='gcs_first':act=torch.where(m[...,1]!=0,1,torch.where(m[...,2]!=0,2,0))
  elif mode=='peer_only':act=torch.where(m[...,2]!=0,2,0)
  elif mode=='gcs_only':act=torch.where(m[...,1]!=0,1,0)
  elif mode=='silent':act=torch.zeros((envs,6),dtype=torch.int32,device='cuda:0')
  else:raise ValueError(mode)
  act=act.to(torch.int32)
  total[1]+=(act==1).sum();total[2]+=(act==2).sum()
  if motion_mode=='scripted_spread':
   delta=destinations-positions[:,:6,:2]
   action_xy=torch.clamp(0.007*delta-0.03*velocities,-1.0,1.0)
   movement=wp.from_torch(action_xy,dtype=wp.float32)
  elif motion_mode=='stationary':
   movement=motion
  else:raise ValueError(motion_mode)
  w.step(movement,wp.from_torch(act,dtype=wp.int32))
 runtime_ms=1000*(time.perf_counter()-starts)
 net=w.network.data
 snapshot={k:net[k].numpy() for k in ('stats_gcs','stats_peer','stats_mac_ack','stats_e2e','stats_retry','stats_drop','stats_ttl','stats_loop','pdr_gcs_offered','pdr_gcs_received','pdr_invalid','overflow','q_count','route_hop','route_dist','route_expiry','hello_rx_at_us','now','gain','radio_alive','gcs_latest','tx_airtime')}
 age=snapshot['now'][:,None,None]-snapshot['hello_rx_at_us']
 valid_hello=(snapshot['hello_rx_at_us']>=0)&(age<2000000)&(age>=0)
 eh=np.arange(7);valid_hello[:,eh,eh]=False
 rt=snapshot['route_hop'][:,:6,6];r_exp=snapshot['route_expiry'][:,:6,6];current=snapshot['now'][:,None]
 valid=(rt>=0)&(r_exp>current)
 snr=snapshot['gain']*.1/UAVNETSIM_NOISE_W
 neighbors=(snr[:,:6,:6]>=UAVNETSIM_SNR_TH_LIN)
 neighbors[:,np.arange(6),np.arange(6)]=False
 gcs_phy=(snr[:,:6,6]>=UAVNETSIM_SNR_TH_LIN)
 def vals(key):
  x=snapshot[key]
  return int(x.sum())
 d={
  'variant':variant,'mode':mode,'motion':motion_mode,
  'final_positions_sha256':hashlib.sha256(w.buffers['positions'].numpy().tobytes()).hexdigest(),
  'truth_sha256':hashlib.sha256(w.buffers['truth'].numpy().tobytes()).hexdigest(),'envs':envs,'steps':steps,'seed':seed,'duration_ms':round(runtime_ms,3),
  'obs_dim_raw':int(w.buffers['obs'].shape[-1]),'phy_model':p.obstacle_model,
  'uav_dist_to_gcs_mean_m':float(np.linalg.norm(w.buffers['positions'].numpy()[:,:6,:2],axis=-1).mean()),
  'gcs_requests':int(total[1].item()),'peer_requests':int(total[2].item()),
  'gcs_packets_delivered':vals('stats_gcs'),'peer_packets_delivered':vals('stats_peer'),
  'mac_acks':vals('stats_mac_ack'),'e2e_acks':vals('stats_e2e'),
  'retry_events':vals('stats_retry'),'packet_drops':vals('stats_drop'),
  'ttl_drops':vals('stats_ttl'),'route_loop_drops':vals('stats_loop'),
  'pdr_gcs_offered':vals('pdr_gcs_offered'),'pdr_gcs_received':vals('pdr_gcs_received'),
  'pdr_invalid_worlds':int(np.any(snapshot['pdr_invalid']!=0,axis=1).sum()),
  'overflow_worlds':int((snapshot['overflow']!=0).sum()),
  'done_worlds':int(w.buffers['done'].numpy().sum()),
  'mean_queue_occupancy_per_radio':float(snapshot['q_count'].mean()),
  'max_queue_depth':int(snapshot['q_count'].max()),
  'queue_full_radios':int((snapshot['q_count']>=p.queue_capacity).sum()),
  'gcs_routes_valid_uav_frac':float(valid.mean()),
  'gcs_routes_multihop_uav_frac':float(((rt!=6)&valid).mean()),
  'uav_gcs_phy_snr_reachable_frac':float(gcs_phy.mean()),
  'uav_uav_phy_snr_reachable_frac':float(neighbors.sum()/(envs*6*5)),
  'valid_hello_per_uav_mean':float(valid_hello[:,:6,:6].sum()/(envs*6)),
  'gcs_cells_with_received_generation_total':int((snapshot['gcs_latest']>=0).sum()),
  'gcs_cells_received_per_env_mean':float((snapshot['gcs_latest']>=0).sum(axis=1).mean()),
  'last_step_radio_airtime_us_sum':int(snapshot['tx_airtime'].sum()),
  'last_step_airtime_per_radio_mean_us':float(snapshot['tx_airtime'].mean()),
  'gcs_true_positive_latched_cells':int(w.buffers['gcs_tp'].numpy().sum()),
  'gcs_false_positive_current_cells':int(w.buffers['gcs_fp'].numpy().sum()),
  'gcs_false_positive_ever_cells':int(w.buffers['gcs_fp_ever'].numpy().sum()),
  'gcs_received_over_offered_at_cutoff':float(vals('pdr_gcs_received')/max(1,vals('pdr_gcs_offered'))),
  'pdr_at_cutoff_is_not_matured_10s_cohort':True,
  'tx_power_w':float(p.tx_power_w),
  'mac_cca_threshold_dbm':float(p.cca_threshold_dbm),
  'mac_noise_power_w':float(p.noise_power_w),
  'mac_snr_threshold_db':float(p.snr_threshold_db),
  'queue_capacity':int(p.queue_capacity),
  'data_frame_profile':p.data_frame_profile,
  'data_header_us':int(w.network.dims.data_header_us),
  'overlap_weighted_sinr':bool(p.overlap_weighted_sinr_optin),
  'decouple_wait_ack':bool(p.decouple_wait_ack),
  'upstream_hello_jitter':bool(p.upstream_hello_jitter),
  'hello_interval_seconds':0.5,
  'route_ttl_seconds':2.0,
 }
 known=snapshot['gcs_latest']>=0
 if np.any(known):
  latest=snapshot['gcs_latest']
  last_rx=net['gcs_last_rx_us'].numpy()
  epoch=net['mission_epoch_us'].numpy()[:,None]
  t_now=(snapshot['now']-net['mission_epoch_us'].numpy())[:,None]/1e6
  ages=t_now-latest
  delays=(last_rx-epoch)/1e6-latest
  d['gcs_latest_age_median_s']=float(np.median(ages[known]))
  d['gcs_latest_age_p95_s']=float(np.percentile(ages[known],95))
  d['gcs_latest_delivery_delay_median_s']=float(np.median(delays[known]))
  d['gcs_latest_delivery_delay_p95_s']=float(np.percentile(delays[known],95))
 else:
  for key in ('gcs_latest_age_median_s','gcs_latest_age_p95_s',
              'gcs_latest_delivery_delay_median_s','gcs_latest_delivery_delay_p95_s'):
   d[key]=None
 print(json.dumps(d,ensure_ascii=False),flush=True)
 return d

def main():
 p=argparse.ArgumentParser(description='GPU V298 A2A full mission networking audit, policy-independent moving UAV diagnostics')
 p.add_argument('--envs',type=int,default=128)
 p.add_argument('--steps',type=int,default=90)
 p.add_argument('--motion',choices=('scripted_spread','stationary'),default='scripted_spread')
 p.add_argument('--modes',nargs='+',choices=('gcs_first','peer_only','gcs_only','silent'),default=('gcs_first','peer_only','gcs_only','silent'))
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--seed',type=int,default=44)
 p.add_argument('--variants',nargs='+',choices=('v298','queue200_only','sinr_weighted_only','ack_wait_only','hello_jitter_only','v309','v311'),default=('v298','v309'))
 a=p.parse_args()
 if not (1<=a.envs<=4096 and 1<=a.steps<=1000):
  p.error('supported audit range: 1..4096 environments and 1..1000 steps')
 result={'status':'V310_V298_V309_PAIRED_REAL_GPU_NETWORK_MEASURED',
         'scope':'Pinned V298 scenario + scripted movement; NOT trained MATD3, matched same trajectory and ground truth, not full UavNetSim parity',
         'scenario_file':str(SCENARIO.relative_to(ROOT)), 'seed':a.seed,'envs':a.envs,'steps':a.steps,
         'variants':a.variants,
         'results':[run(m,a.envs,a.steps,a.motion,seed=a.seed,variant=v)
                    for m in a.modes for v in a.variants]}
 # Enforce identical final flight trajectories and target truths for each matched
 # policy condition: networking is the independent variable, not geometry.
 for mode in a.modes:
  matched = {r["variant"]:r for r in result["results"] if r["mode"]==mode}
  if "v298" in matched and "v309" in matched:
   for key in ("final_positions_sha256", "truth_sha256"):
    assert matched["v298"][key] == matched["v309"][key], f"unfair A/B {mode}: {key} differs"
  if "v311" in matched and "v309" in matched:
   for key in ("final_positions_sha256", "truth_sha256"):
    assert matched["v311"][key] == matched["v309"][key], f"V311 source changed ground truth or flight {mode}: {key}"
   # V311 must preserve V309 packet behavior: only how constants are sourced changed.
   for key in ("gcs_packets_delivered","peer_packets_delivered","mac_acks",
               "e2e_acks","retry_events","packet_drops","ttl_drops",
               "route_loop_drops","gcs_cells_with_received_generation_total",
               "overflow_worlds","max_queue_depth"):
    assert matched["v311"][key] == matched["v309"][key], (
        f"V311 changed V309 network behavior in {mode}: {key}: "
        f"{matched['v309'][key]} -> {matched['v311'][key]}"
    )
 result["same_geometry_and_final_trajectory_by_mode"] = True
 a.output.parent.mkdir(parents=True,exist_ok=True)
 a.output.write_text(json.dumps(result,indent=2)+'\n')
 print('V300_NETWORK_MISSION_AUDIT_SAVED',a.output,flush=True)

if __name__=='__main__':main()
