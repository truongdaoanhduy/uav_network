#!/usr/bin/env python3
"""Paired seed RF factorial pilot; DOES NOT substitute 900-step scientific G03/G06."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import yaml
from zhang_xue.environment.configuration import EnvConfigV54
from zhang_xue.environment.core import ZhangXue7NodePacketEnv

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml'
RF = ROOT / 'research/zhang_xue/configs/scenario_v105_ds_rf_stress_1km.yaml'

def run(seed: int, steps: int, noise: float, peer: bool, mule: bool, trace):
    data = yaml.safe_load(BASE.read_text())
    data.update(mac_noise_power_w=float(noise),enable_peer_dissemination=bool(peer),
                enable_data_mule_forwarding=bool(mule),sensor_rng_mode='counter_keyed')
    cfg = EnvConfigV54(**data)
    env = ZhangXue7NodePacketEnv(cfg)
    env.reset(seed=seed)
    cum_r = 0.0
    info = {}
    for t in range(steps):
        # Fixed, target-blind sector-patrol controls: no target truth or GCS ledger.
        n = env.actor_n
        loc = env.positions[:n,:2]
        xs = 100.0 + (np.arange(n) + 0.5) * (800.0/n)
        gy = np.where(((np.arange(n)+t//45)%2)==0,850.0,150.0)
        goal = np.stack((xs,gy),axis=1)
        d = goal-loc
        commands = d / np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1.) * cfg.v_max_mps
        # Fixed app-controller: GCS_SEND if mask allows, otherwise NO_SEND.
        mask = env._build_obs_state_mask()[2]
        comm = np.where(mask[:,1] != 0,1,0).astype(np.int32)
        _,_,_,reward,term,trunc,info = env.step(commands.astype(np.float32),comm)
        cum_r += reward
        trace.write(json.dumps(dict(seed=seed,t=t+1,noise_w=noise,peer=peer,mule=mule,
            reward=reward,term=bool(term),trunc=bool(trunc),gcs_tp_confirmed=info.get('gcs_tp_confirmed'),
            gcs_tp_active_confirmed=info.get('gcs_tp_active_confirmed'),
            gcs_fp_ever_confirmed=info.get('gcs_fp_ever_confirmed'),
            delivered_cell_coverage_pct=info.get('delivered_cell_coverage_pct'),
            data_delivered_gcs=info.get('data_delivered_gcs')))+'\n')
        if term or trunc: break
    return dict(seed=seed,steps=int(info.get('step',0)),noise_w=noise,peer=peer,mule=mule,
                reward_sum=cum_r,gcs_tp_confirmed=info.get('gcs_tp_confirmed'),
                gcs_tp_active_confirmed=info.get('gcs_tp_active_confirmed'),
                gcs_fp_ever_confirmed=info.get('gcs_fp_ever_confirmed'),
                delivered_cell_coverage_pct=info.get('delivered_cell_coverage_pct'),
                data_delivered_gcs=info.get('data_delivered_gcs'),
                pdr_gcs=info.get('pdr_gcs'),min_battery_pct=info.get('min_battery_pct'),
                terminated=bool(info.get('terminated',False)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=90)
    p.add_argument('--seeds',type=int,nargs='+',default=[44,45,46]);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();base=yaml.safe_load(BASE.read_text());rf=yaml.safe_load(RF.read_text())
    different={k:[base.get(k),rf.get(k)] for k in sorted(set(base)|set(rf)) if base.get(k)!=rf.get(k)}
    expected={'mac_noise_power_w','enable_peer_dissemination','enable_data_mule_forwarding'}
    if set(different)!=expected:raise ValueError(f'RF configuration differs beyond isolated factors: {different}')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    combinations=[('base',base['mac_noise_power_w'],False,False),
                  ('noise_only',rf['mac_noise_power_w'],False,False),
                  ('peer_mule_only',base['mac_noise_power_w'],True,True),
                  ('rf_full',rf['mac_noise_power_w'],True,True)]
    trials=[]
    trace_path=a.output.with_suffix('.jsonl')
    with trace_path.open('w',encoding='utf8') as trace:
        for label,noise,peer,mule in combinations:
            for seed in a.seeds:
                x=run(seed,a.steps,noise,peer,mule,trace)
                x['treatment']=label
                trials.append(x)
                print('TRIAL',label,seed,'TP',x['gcs_tp_confirmed'],'DATA',x['data_delivered_gcs'],flush=True)
    out={'gate':'V129_C20_RF_FACTORIAL_SHORT_PILOT','strict_scope':f'{a.steps}-step CPU pilot, not full mission or physical calibration',
         'seed_list':a.seeds,'steps':a.steps,'yaml_differences':different,'trials':trials,
         'trace_jsonl':str(trace_path),'status':'COMPLETED_EXPERIMENT_NOT_SCIENTIFIC_FREEZE'}
    a.output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print('COMPLETE',a.output)
if __name__=='__main__':main()
