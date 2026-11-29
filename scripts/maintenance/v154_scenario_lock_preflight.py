#!/usr/bin/env python3
"""V154 preflight: fail closed before ANY new paper-comparable V103 training.

Do not modify the already-running V151 process. This is a standalone gate
to call before next experiment; it does not monkeypatch older launchers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.communication.common import GCS_POS_M

FROZEN_V103_SHA='3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5'
FROZEN_CANONICAL_ALGO_SHA='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'

def main(argv=None)->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario',type=Path,default=ROOT/'research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml')
    p.add_argument('--episode-steps',type=int,required=True)
    p.add_argument('--algorithm',choices=('masac','matd3'),required=True)
    p.add_argument('--runtime-set',action='append',default=[],help='Any dynamic scenario override blocks this freeze gate')
    p.add_argument('--output',type=Path)
    args=p.parse_args(argv)
    cfg=load_scenario(args.scenario)
    canon=ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'
    hashes=dict(scenario=hashlib.sha256(args.scenario.read_bytes()).hexdigest(),
        canonical_algorithm=hashlib.sha256(canon.read_bytes()).hexdigest())
    checks={
       'V103_SCENARIO_BYTE_IDENTITY':hashes['scenario']==FROZEN_V103_SHA,
       'CANONICAL_ALGORITHM_BYTE_IDENTITY':hashes['canonical_algorithm']==FROZEN_CANONICAL_ALGO_SHA,
       'NO_DYNAMIC_SCENARIO_OVERRIDE':not args.runtime_set,
       'EXACT_TRAINING_HORIZON_H900':args.episode_steps==900,
       'YAML_HORIZON_H900':cfg.safety_horizon_s==900,
       'SIX_UAV':cfg.num_uavs==6,
       'FIXED_1KM_MAP':cfg.map_size_m==1000.0,
       'FIXED_ALTITUDE_50M':cfg.uav_alt_m==50.0,
       'GRID_20X20':cfg.grid_w==20,
       'FIFTEEN_TARGETS':cfg.num_targets==15,
       'DS_ONLY_RAW_U16':cfg.belief_inference_mode=='dempster_shafer' and cfg.static_evidence_mode=='raw_u16_count',
       'NO_PEER_MULE':not cfg.enable_peer_dissemination and not cfg.enable_data_mule_forwarding,
       'TX_POWER_FIXED_100MW':not cfg.enable_tx_power_control and abs(cfg.tx_power_w-0.1)<=1e-12,
       'NO_EXTRA_MOTION_ACTIONS':not cfg.enable_gimbal_azimuth_action,
       'OBS_549':cfg.obs_schema_v2 and cfg.obs_map_side==10,
       'FIRST_VISIT_REWARD':cfg.exploration_reward_mode=='first_visit',
       'GCS_FROZEN':tuple(GCS_POS_M)==(50.0,50.0,15.0),
    }
    report=dict(
        gate='V154_SCENARIO_FIRST_LOCK_PREFLIGHT',
        status='PASS_SCENARIO_H900' if all(checks.values()) else 'BLOCKED_NOT_FROZEN_V103',
        checked_at_utc=datetime.now(timezone.utc).isoformat(),
        algorithm=args.algorithm,requested_episode_steps=args.episode_steps,
        yaml_safety_horizon_s=cfg.safety_horizon_s,
        runtime_overrides=args.runtime_set,sha256=hashes,checks=checks,
        blocker_keys=[k for k,v in checks.items() if not v],
        scope='This gate protects future research commands; running Vast V151 is unaffected.')
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return 0 if all(checks.values()) else 2

if __name__=='__main__':
    raise SystemExit(main())
