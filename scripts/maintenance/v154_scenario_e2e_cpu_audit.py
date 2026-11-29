#!/usr/bin/env python3
"""V154 CPU full-horizon real-environment audit; no learner training."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.core import ZhangXue7NodePacketEnv

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenario',type=Path,default=ROOT/'research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml')
    parser.add_argument('--seed',type=int,default=44)
    parser.add_argument('--steps',type=int,default=900)
    parser.add_argument('--motion',choices=('stationary','patrol'),default='patrol')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--jsonl',type=Path,required=True)
    a=parser.parse_args()
    cfg=load_scenario(a.scenario)
    env=ZhangXue7NodePacketEnv(cfg,seed=a.seed)
    obs,state,mask=env.reset(seed=a.seed)
    flags=dict(shape=(obs.shape==(6,549) and state.shape==(3294,) and mask.shape==(6,3)),
        targets=(int(env.true_targets.sum())==15),
        actions=(not cfg.enable_peer_dissemination and not cfg.enable_tx_power_control
                 and cfg.belief_inference_mode=='dempster_shafer'
                 and cfg.static_evidence_mode=='raw_u16_count'
                 and abs(cfg.tx_power_w-0.1)<1e-15),
        no_nonfinite=True, clock_consistency=True, position_bounds=True,
        battery_nonincrease=True, gcs_stationary=True, obs_finite=True,
        mask_off=True, ds_mass_valid=True, safety_no_violation=True,
        queue_no_overflow=True, horizon_semantics=True)
    truth=env.true_targets.copy()
    previous_battery=env.battery_j.copy()
    gcs0=env.positions[env.gcs_id].copy()
    safety_count=max_queue=0
    min_battery=1.
    max_reward=0.
    start=time.monotonic()
    check_cells=(0,1,5,42,127,199,255,301,399)
    info=None
    a.jsonl.parent.mkdir(parents=True,exist_ok=True)
    with a.jsonl.open('w') as f:
        for t in range(a.steps):
            velocities=np.zeros((6,2),dtype=np.float32)
            if a.motion=='patrol':
                angle=np.arange(6,dtype=np.float32)*2*np.pi/6+((t//60)%4)*(np.pi/2)
                velocities[:,0]=4*np.cos(angle)
                velocities[:,1]=4*np.sin(angle)
            communication=np.where(mask[:,1],1,0).astype(np.int32)
            obs,state,mask,reward,terminated,truncated,info=env.step(velocities,communication)
            flags['no_nonfinite'] &= bool(math.isfinite(reward)
                and np.isfinite(env.positions).all() and np.isfinite(env.battery_j).all())
            flags['clock_consistency'] &= bool(env.net.sim_time_us-env.epoch_us==int((t+1)*cfg.dt_s*1e6))
            flags['position_bounds'] &= bool(np.all(env.positions[:6,:2]>=0.)
                and np.all(env.positions[:6,:2]<=cfg.map_size_m))
            flags['battery_nonincrease'] &= bool(np.all(env.battery_j<=previous_battery+1e-6)
                and np.all(env.battery_j>=-1e-9))
            flags['gcs_stationary'] &= bool(np.array_equal(env.positions[6],gcs0))
            flags['obs_finite'] &= bool(obs.shape==(6,549) and np.isfinite(obs).all())
            flags['mask_off'] &= bool(mask.shape==(6,3) and np.all(mask[:,2]==0))
            flags['targets'] &= bool(np.array_equal(truth,env.true_targets))
            flags['safety_no_violation'] &= not bool(info['safety_violation'])
            if info['safety_violation']: safety_count+=1
            for cell in check_cells:
                masses=env._fused_cell(6,cell,now_s=t+1.)
                flags['ds_mass_valid'] &= bool(np.isfinite(masses).all()
                    and min(masses)>=-1e-5 and max(masses)<=1.+1e-5
                    and abs(sum(masses)-1.)<=2e-5)
            flags['queue_no_overflow'] &= bool(int(env.net.stats['drop_qfull'])==0 and all(len(r.queue)<=env.net.queue_cap for r in env.net.radios))
            max_queue=max(max_queue,max(len(r.queue) for r in env.net.radios))
            min_battery=min(min_battery,float(np.min(env.battery_j/cfg.e_max_j)))
            max_reward=max(max_reward,abs(float(reward)))
            previous_battery=env.battery_j.copy()
            if (t+1)%100==0 or t==0 or terminated or truncated:
                row=dict(step=t+1,reward=float(reward),terminated=bool(terminated),
                    truncated=bool(truncated),safety_violation=info['safety_violation'],
                    min_battery_j=float(env.battery_j.min()),
                    gcs_delivered=int(env.net.stats['data_delivered_gcs']),
                    local_tp=int(info['local_tp_discovered']),
                    gcs_tp=int(info['gcs_tp_active_confirmed']),
                    false_positives_ever=int(info['gcs_fp_ever_confirmed']),
                    drop_qfull=int(env.net.stats['drop_qfull']),
                    drop_ttl=int(env.net.stats['drop_ttl']),
                    observed_pct=float(info['true_area_observed_pct']),
                    delivered_area_pct=float(info['delivered_cell_coverage_pct']),
                    max_queue=int(max_queue),
                    gcs_uncertainty=float(info['gcs_mean_uncertainty_u']),
                    mac_ack_ok=int(env.net.stats['mac_ack_ok']),
                    sim_time_us=int(env.net.sim_time_us))
                f.write(json.dumps(row,sort_keys=True)+'\n')
                f.flush()
            if terminated or truncated: break
    if info:
        flags['horizon_semantics'] &= bool(
            (env.t<cfg.safety_horizon_s and info['terminated'] and not info['truncated'])
            or (env.t==cfg.safety_horizon_s and (info['terminated'] or info['truncated']))
            or (a.steps<cfg.safety_horizon_s and env.t==a.steps))
    result=dict(status='PASS' if all(flags.values()) else 'FAIL',flags=flags,
        scenario_sha256=hashlib.sha256(a.scenario.read_bytes()).hexdigest(),
        hello_warmup_epoch_us=int(env.epoch_us),
        seed=a.seed,motion=a.motion,requested_steps=a.steps,actual_steps=env.t,
        episode_end=bool(info['terminated'] or info['truncated']) if info else False,
        termination_reason=info['termination_reason'] if info else None,
        gcs_delivered=int(env.net.stats['data_delivered_gcs']),
        mac_ack_ok=int(env.net.stats['mac_ack_ok']),queue_max=max_queue,
        drop_qfull=int(env.net.stats['drop_qfull']),
        drop_ttl=int(env.net.stats['drop_ttl']),
        drop_loop=int(env.net.stats['drop_loop']),
        drop_retx=int(env.net.stats['drop_retx']),
        gcs_fp_ever=int(info['gcs_fp_ever_confirmed']),
        safety_violation_steps=safety_count,
        local_tp=int(info['local_tp_discovered']),gcs_tp=int(info['gcs_tp_active_confirmed']),
        observed_pct=float(info['true_area_observed_pct']),
        delivered_area_pct=float(info['delivered_cell_coverage_pct']),
        min_battery_frac=min_battery,max_reward_abs=max_reward,
        runtime_sec=round(time.monotonic()-start,3),
        scope='TRUE_CPU_EVENT_STEPS_NO_RL_LEARNER')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return 0 if all(flags.values()) else 2

if __name__=='__main__': raise SystemExit(main())
