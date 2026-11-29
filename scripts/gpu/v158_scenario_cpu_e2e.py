#!/usr/bin/env python3
"""Read-only E2E CPU scenario evidence; no learner or GPU. V158 audit-only instrument."""
from __future__ import annotations
from dataclasses import replace
import argparse, hashlib, json, math, pathlib, sys, time
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/zhang_xue/src'))
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.core import ZhangXue7NodePacketEnv
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'

def run(seed:int,mode:str,output:pathlib.Path,stop_and_wait:bool=False)->dict:
    cfg=replace(load_scenario(SCENARIO),cpu_stop_and_wait_pending_gate=bool(stop_and_wait))
    env=ZhangXue7NodePacketEnv(cfg)
    obs,global_obs,mask=env.reset(seed=seed)
    start_clock=env.net.sim_time_us
    gcs=env.positions[-1].copy()
    initial_truth=int(env.true_targets.sum())
    flags={k:True for k in ('shape','target_count','static_gcs','clock','finite','monotonic_battery','finite_obs',
                            'action_mask_peer_disabled','position_map_bounds','battery_bounds',
                            'safety_failure_zero','terminal_consistent','true_1000_step_semantics','not_stale_net')}
    flags['shape']=bool(obs.shape==(6,549) and global_obs.shape==(3294,) and mask.shape==(6,3))
    flags['target_count']=initial_truth==cfg.num_targets
    flags['action_mask_peer_disabled']=bool(np.all(mask[:,2]==0))
    flags['static_gcs']=bool(np.array_equal(env.positions[-1],gcs))
    previous_battery=env.battery_j.copy()
    previous_sim_time=start_clock
    logs=output.with_suffix('.jsonl')
    first_problems=[]
    # Reject malformed input and ensure mission/network states are unchanged.
    before=(env.t,env.net.sim_time_us,env.battery_j.copy(),env.positions.copy())
    rejection_ok=False
    try:
        env.step(np.full((6,2),np.nan),np.ones(6,np.int32))
    except ValueError:
        rejection_ok=(env.t==before[0] and env.net.sim_time_us==before[1] and
                      np.array_equal(env.battery_j,before[2]) and np.array_equal(env.positions,before[3]))
    flags['invalid_action_rejected_atomically']=bool(rejection_ok)
    angles=np.linspace(0.0,2*np.pi,6,endpoint=False)
    ended=False
    max_reward=0.0;total_reward=0.0;max_queue=0;max_battery_increase=0.0
    started=time.monotonic()
    with logs.open('w') as stream:
        for step in range(1,1001):
            action=np.zeros((6,2),dtype=np.float64)
            if mode=='patrol':
                d=1 if (step//60)%2==0 else -1
                action[:,0]=d*0.25*cfg.v_max_mps*np.cos(angles)
                action[:,1]=d*0.25*cfg.v_max_mps*np.sin(angles)
            elif mode=='aggressive':
                rs=np.random.default_rng(10000+seed*1009+step)
                action[:,:]=rs.uniform(-cfg.v_max_mps,cfg.v_max_mps,(6,2))
            elif mode!='stationary':raise ValueError(mode)
            prev_t=env.t
            obs,state,mask,reward,term,trunc,info=env.step(action,np.ones(6,dtype=np.int32))
            expected_us=start_clock+step*round(cfg.dt_s*1e6)
            current=dict(
                shape=bool(obs.shape==(6,549) and state.shape==(3294,) and mask.shape==(6,3)),
                clock=bool(env.t==step==prev_t+1 and env.net.sim_time_us==expected_us),
                not_stale_net=bool(env.net.sim_time_us>previous_sim_time),
                finite=bool(np.isfinite(reward) and np.isfinite(env.positions).all() and np.isfinite(env.battery_j).all()),
                finite_obs=bool(np.isfinite(obs).all() and np.isfinite(state).all()),
                action_mask_peer_disabled=bool(np.all(mask[:,2]==0)),
                static_gcs=bool(np.array_equal(env.positions[-1],gcs)),
                monotonic_battery=bool(np.all(env.battery_j<=previous_battery+1e-7)),
                battery_bounds=bool(np.all(env.battery_j>=-0.05) and np.all(env.battery_j<=env.batt_cfg.e_max_j+0.05)),
                position_map_bounds=bool(np.all(env.positions[:6,:2]>=0.0) and np.all(env.positions[:6,:2]<=cfg.map_size_m)),
                safety_failure_zero=not bool(info['safety_violation']),
                terminal_consistent=bool(not(term and trunc)),
            )
            for k,ok in current.items():
                flags[k]=flags.get(k,True) and ok
                if not ok and len(first_problems)<30:first_problems.append({'step':step,'gate':k,'info':str(info.get('termination_reason',''))})
            max_battery_increase=max(max_battery_increase,float(np.max(env.battery_j-previous_battery)))
            previous_battery=env.battery_j.copy()
            previous_sim_time=env.net.sim_time_us
            max_reward=max(max_reward,abs(float(reward)))
            total_reward+=float(reward)
            max_queue=max(max_queue,max(len(r.queue) for r in env.net.radios))
            if step%25==0 or term or trunc or step==1:
                row=dict(seed=seed,mode=mode,step=step,sim_time_us=env.net.sim_time_us,
                         elapsed_sim_s=(env.net.sim_time_us-start_clock)/1e6, rewards=float(reward),
                         min_battery_j=float(env.battery_j.min()), max_battery_j=float(env.battery_j.max()),
                         active_uavs=int(info['active_uavs']), reward_cumulative=total_reward,
                         gcs_tp=int(info['gcs_tp_active_confirmed']), local_tp=int(info['local_tp_discovered']),
                         coverage_pct=float(info['true_area_observed_pct']),delivered_area_pct=float(info['delivered_cell_coverage_pct']),
                         data_delivered_gcs=int(info['data_delivered_gcs']),mac_ack_ok=int(info['mac_ack_ok']),
                         overflow=int(env.net.stats['drop_qfull']),safety=bool(info['safety_violation']),
                         terminated=bool(term),truncated=bool(trunc),reason=int(info['termination_reason']))
                stream.write(json.dumps(row)+'\n')
            if term or trunc:
                ended=True
                break
    flags['true_1000_step_semantics']=bool(ended and ((trunc and env.t==1000) or (term and env.t<=1000)))
    flags['target_count']=flags['target_count'] and int(env.true_targets.sum())==cfg.num_targets
    status='PASS' if all(flags.values()) else 'FAIL'
    stats={k:int(v) for k,v in env.net.stats.items() if isinstance(v,(int,np.integer))}
    result={'status':status,'scope':'CPU true event-driven MAC; no RL training','scenario':str(SCENARIO),
        'scenario_sha256':hashlib.sha256(SCENARIO.read_bytes()).hexdigest(),'seed':seed,'mode':mode,
        'effective_cpu_stop_and_wait_pending_gate':bool(stop_and_wait),
        'requested_steps':1000,'actual_steps':env.t,'terminated':bool(term),'truncated':bool(trunc),
        'termination_reason':int(info['termination_reason']), 'episode_end':ended,
        'flags':flags,'first_failures':first_problems,'cpu_event_stats':stats,
        'max_queue_len':max_queue,'max_abs_reward':max_reward,'total_reward':total_reward,
        'max_battery_increase_j':max_battery_increase,
        'remaining_min_battery_j':float(env.battery_j.min()),'active_uavs':int(info['active_uavs']),
        'data_delivered_gcs':int(info['data_delivered_gcs']),'gcs_tp':int(info['gcs_tp_active_confirmed']),
        'local_tp':int(info['local_tp_discovered']),
        'runtime_seconds':round(time.monotonic()-started,3),'hello_warmup_us':start_clock}
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--mode',choices=('patrol','stationary','aggressive'),required=True)
    ap.add_argument('--output',type=pathlib.Path,required=True)
    ap.add_argument('--stop-and-wait',action='store_true',help='EXPERIMENTAL CPU parity mode; V157 baseline defaults OFF')
    a=ap.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    return 0 if run(a.seed,a.mode,a.output,stop_and_wait=a.stop_and_wait)['status']=='PASS' else 2
if __name__=='__main__':raise SystemExit(main())
