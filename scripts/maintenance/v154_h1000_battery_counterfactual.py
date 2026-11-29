#!/usr/bin/env python3
"""Counterfactual ONLY: V103 with H1000 runtime override, 0m/s command."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.core import ZhangXue7NodePacketEnv

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=45)
    p.add_argument('--runtime-horizon',type=int,default=1000)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    cfg=load_scenario(ROOT/'research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml')
    yaml_horizon=cfg.safety_horizon_s
    cfg.safety_horizon_s=args.runtime_horizon
    env=ZhangXue7NodePacketEnv(cfg,seed=args.seed)
    obs,state,mask=env.reset(seed=args.seed)
    first_any_depleted=None
    for step in range(args.runtime_horizon):
        obs,state,mask,reward,term,trunc,info=env.step(
            np.zeros((6,2),dtype=np.float32),
            np.where(mask[:,1],1,0).astype(np.int32))
        if first_any_depleted is None and np.any(env.battery_j<=0):
            first_any_depleted=env.t
        if term or trunc:
            break
    result=dict(
        kind='CPU_COUNTERFACTUAL_NOT_TRAINING',
        yaml_horizon=yaml_horizon,runtime_horizon=args.runtime_horizon,
        seed=args.seed,actual_ended_at_step=env.t,
        terminated=bool(term),truncated=bool(trunc),
        termination_reason=int(info['termination_reason']),
        first_any_battery_depletion_step=first_any_depleted,
        battery_remaining_min_j=float(env.battery_j.min()),
        battery_remaining_max_j=float(env.battery_j.max()),
        gcs_tp=int(info['gcs_tp_active_confirmed']),
        safety_violation=bool(info['safety_violation']),
        source_configuration_unmodified_on_disk=True,
    )
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return 0
if __name__=='__main__':raise SystemExit(main())
