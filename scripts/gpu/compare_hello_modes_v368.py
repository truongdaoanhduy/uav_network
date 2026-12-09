#!/usr/bin/env python3
"""V368 paired-seed pilot: always-periodic HELLO, learned vs fixed HELLO TX power.

HELLO schedule and DSDV are unchanged in both arms. World is CPU Warp;
the learner may use CUDA. Uses the same seeds and scenarios, NOT identical
learned trajectories (actor output size and actions differ).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

MODES=('learned_both','fixed_hello_learn_data')
FIELDS=('hello_packets','peer_packets','gcs_packets',
        'peer_max_count_gain','gcs_max_count_gain','mac_retries',
        'radio_energy_j','mission_reward_total','reward_total',
        'training_updates','replay_transitions_generated')


def run_comparison(*,seeds:tuple[int,...],envs:int,steps:int,batch_size:int,
                   learning_starts:int,updates_per_step:int,learner_device:str):
    if len(seeds)==0 or len(set(seeds))!=len(seeds):
        raise ValueError('At least one unique seed required')
    if steps<=0 or envs<=0:
        raise ValueError('Positive envs and steps required')
    results=[]
    for seed in seeds:
        for mode in MODES:
            trial=run_one_hop_cpu_v365(
                envs=envs,steps=steps,seed=seed,batch_size=batch_size,
                learning_starts=learning_starts,updates_per_step=updates_per_step,
                learner_device=learner_device,power_mode=mode,
                max_learned_power_w=.5)
            record={k:trial[k] for k in FIELDS}
            record.update(seed=seed,power_mode=mode,
                mean_p_hello_w=trial['mean_p_hello_w'],
                mean_p_data_w=trial['mean_p_data_w'],
                hello_power_learned=trial['hello_power_learned'],
                data_power_learned=trial['data_power_learned'],
                actor_continuous_learned_dim=trial['actor_continuous_learned_dim'],
                mac_overflow_worlds=trial['mac_overflow_worlds'])
            if trial['mac_overflow_worlds']>0:
                raise RuntimeError(f'Invalid overflow seed={seed} mode={mode}')
            results.append(record)
    n=envs*steps*len(seeds)
    aggregate={}
    for mode in MODES:
        rows=[r for r in results if r['power_mode']==mode]
        summed={k:sum(row[k] for row in rows) for k in FIELDS}
        aggregate[mode]={
            **summed,'mean_p_hello_w':sum(r['mean_p_hello_w'] for r in rows)/len(rows),
            'mean_p_data_w':sum(r['mean_p_data_w'] for r in rows)/len(rows),
            'gcs_packets_per_world_step':summed['gcs_packets']/n,
            'gcs_gain_per_world_step':summed['gcs_max_count_gain']/n,
            'radio_j_per_world_step':summed['radio_energy_j']/n,
            'reward_per_world_step':summed['reward_total']/n,
        }
    return dict(
        profile='V368_TWO_TRAINABLE_ACTOR_HEADS_COMPARE_HELLO_RF',
        note='Same seeds/scenarios, but learned flight trajectories differ; not a causal controlled PHY replay.',
        world_device='cpu',learner_device=learner_device,
        envs=envs,steps=steps,seeds=list(seeds),
        hello_period_s=.5,hello_frame_bytes=110,
        modes=list(MODES),results=results,aggregate=aggregate,
        full_training_completed=False,cuda_world_parity_tested=False,
    )


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',default=[44,55,66,77])
    p.add_argument('--envs',type=int,default=4)
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--learning-starts',type=int,default=2)
    p.add_argument('--updates-per-step',type=int,default=1)
    p.add_argument('--learner-device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    result=run_comparison(
        seeds=tuple(a.seeds),envs=a.envs,steps=a.steps,batch_size=a.batch_size,
        learning_starts=a.learning_starts,updates_per_step=a.updates_per_step,
        learner_device=a.learner_device)
    data=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if a.output:
        if a.output.exists():
            raise ValueError(f'Refuse overwrite: {a.output}')
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(data)
    print(data)


if __name__=='__main__':
    main()
