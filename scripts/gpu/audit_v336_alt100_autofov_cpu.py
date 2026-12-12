#!/usr/bin/env python3
"""CPU-only V336 Peer65 AutoFoV100 MATD3 smoke; never starts Kaggle, CUDA, or long training."""
from __future__ import annotations
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.train_fullflow_v336 import build_command,verify_profile_source


def resolve(output:Path,envs:int,steps:int)->list[str]:
    if envs not in (2,4,8,16,32,64,128,256,512,1024):
        raise ValueError("envs must be a supported power of 2")
    if not 2<=steps<=250:
        raise ValueError("CPU audit steps must be in [2,250]")
    cmd=build_command(['--smoke','--output',str(output)])
    def put(key,value):
        cmd[cmd.index(key)+1]=str(value)
    put('--world-device','cpu')
    put('--learner-device','cpu')
    put('--envs',envs)
    put('--steps',steps)
    put('--target-episodes',0)
    learning_starts=max(envs,min(128,envs*(steps-1)))
    put('--batch-size',min(128,envs*steps))
    put('--learning-starts',learning_starts)
    put('--uniform-warmup-transitions',learning_starts)
    put('--replay-capacity',max(2*envs,(4096//envs)*envs))
    if cmd.count('--canonical-v336')!=1:
        raise RuntimeError("Missing V336 scientific identity")
    return cmd


def main()->int:
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--output',required=True,type=Path)
    a.add_argument('--envs',type=int,default=16)
    a.add_argument('--steps',type=int,default=10)
    a.add_argument('--dry-run',action='store_true')
    opts=a.parse_args()
    profile=verify_profile_source()
    cmd=resolve(opts.output,opts.envs,opts.steps)
    if opts.dry_run:
        print(json.dumps(profile,indent=2))
        print(shlex.join(cmd))
        return 0
    proc=subprocess.run(cmd,cwd=ROOT,check=False)
    if proc.returncode:
        return proc.returncode
    data=json.loads(opts.output.read_text())
    if (data.get('integration_pass') is not True or
        data.get('v336_single_production_flow') is not True or
        data.get('world_params',{}).get('obs_schema_v2') is not False or
        data.get('actor_observation_dim')!=65 or
        data.get('v336_uav_altitude_m')!=100.0 or
        data.get('v336_target_obstacle_sensor_radius_m')!=100.0 or
        data.get('v336_peer_sensor_radius_m')!=100.0 or
        data.get('world_steps')!=opts.steps or
        data.get('overflow_checked_steps')!=opts.steps):
        raise RuntimeError("V336 CPU postcondition failed")
    print("V336_CPU_HELLO90_ACTOR65_PASS",
          "worlds",opts.envs,"steps",opts.steps,
          "replay",data.get('replay_rows_inserted'),
          "updates",data.get('updates'))
    return 0


if __name__=='__main__':raise SystemExit(main())
