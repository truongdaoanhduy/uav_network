#!/usr/bin/env python3
"""Benchmark V298 _update_phy() on actual independently generated GPU worlds.

Not comparable to a full MAC or RL vector step. Preallocated worlds; warm kernels;
no movement between timed updates. Uses 1 and 1024 worlds by default.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT / 'research/zhang_xue/src'))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--envs',type=int,nargs='+',default=[1,1024])
    p.add_argument('--repetitions',type=int,default=70)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    assert all(1<=x<=4096 for x in a.envs)
    assert 5<=a.repetitions<=10000
    import numpy as np
    import warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288
    scenario=ROOT/'research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml'
    result={'scope':'V298 original random-world _update_phy kernel only; MAC and training excluded',
            'device':a.device,'seed':a.seed,'results':{}}
    for envs in a.envs:
        params=GPUWorldV80Params.from_yaml(
            scenario,envs=envs,device=a.device,seed=a.seed,
            cw_inclusive_upper=0,enable_strongest_capture=True,
            zhang_force_action=True,zhang_reward_no_shield=True,
            scenario_overrides=('w_loc_team=0.0','exploration_reward_mode=ds_ignorance',
                                'enable_peer_dissemination=true','enable_data_mule_forwarding=true'))
        world=WarpParallelMissionV288(params)
        for _ in range(5):
            world._update_phy()
            wp.synchronize_device(a.device)
        elapsed=[]
        for _ in range(a.repetitions):
            t=time.perf_counter()
            world._update_phy()
            wp.synchronize_device(a.device)
            elapsed.append(1000*(time.perf_counter()-t))
        result['results'][str(envs)]={
            'median_ms':statistics.median(elapsed),
            'p95_ms':float(np.percentile(elapsed,95)),
            'min_ms':min(elapsed),
            'iterations':len(elapsed),
            'different_worlds':envs,
            'directed_links':42*envs,
            'buildings_per_world':10,
        }
        print('NATIVE_V298_A2A_GPU',envs,'worlds,',round(result['results'][str(envs)]['median_ms'],5),'ms median',flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
