#!/usr/bin/env python3
"""V369: HELLO frame 90B DSDV-only vs 110B +20B peer pose, fixed RF power.

Both variants use identical one-hop hybrid MATD3 structure, 95D ABI,
DSDV/CSMA-CA and fixed HELLO RF power (100mW). In the 90B arm all five
7D peer slots are UNKNOWN, not real peer coordinates. Received HELLO90
still creates local neighbor liveness and route-mask evidence.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

MODES=((90,'unknown'),(110,'unknown'),(110,'decoded'))
FIELDS=('hello_packets','peer_packets','gcs_packets','gcs_max_count_gain',
        'peer_max_count_gain','mac_retries','radio_energy_j',
        'reward_total','mission_reward_total','training_updates',
        'replay_transitions_generated')


def compare_hello_frame_v369(*,seeds,envs:int,steps:int,learner_device:str='cpu',
                            batch_size:int=8,learning_starts:int=2):
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError('Require non-empty distinct seeds')
    if not 1<=envs<=1024 or not 1<=steps<=1000:
        raise ValueError('envs/steps outside supported bounds')
    runs=[]
    for seed in seeds:
        for size,observed_mode in MODES:
            r=run_one_hop_cpu_v365(
                envs=envs,steps=steps,seed=seed,batch_size=batch_size,
                learning_starts=learning_starts,updates_per_step=1,
                power_mode='fixed_hello_learn_data',hello_frame_bytes=size,
                peer_observation_mode=observed_mode,
                learner_device=learner_device,max_learned_power_w=.5)
            assert r['hello_frame_bytes']==size and r['hello_always_periodic']
            assert r['hello_peer_telemetry_available']==(size==110)
            assert r['actor_peer_observation_mode']==observed_mode
            if r['mac_overflow_worlds']:
                raise RuntimeError(f'MAC overflow: seed={seed} size={size} peer={observed_mode}')
            runs.append({key:r[key] for key in FIELDS} |
                {'seed':seed,'hello_frame_bytes':size,'actor_peer_observation_mode':observed_mode,
                 'mean_p_hello_w':r['mean_p_hello_w'],
                 'mean_p_data_w':r['mean_p_data_w']})
    totals={}
    for size,observed_mode in MODES:
        selected=[r for r in runs if r['hello_frame_bytes']==size and r['actor_peer_observation_mode']==observed_mode]
        values={key:sum(r[key] for r in selected) for key in FIELDS}
        values['mean_p_hello_w']=sum(r['mean_p_hello_w'] for r in selected)/len(selected)
        values['mean_p_data_w']=sum(r['mean_p_data_w'] for r in selected)/len(selected)
        totals[f'{size}_{observed_mode}']={**values,
            'gcs_gain_per_world_step':values['gcs_max_count_gain']/(envs*steps*len(seeds)),
            'reward_per_world_step':values['reward_total']/(envs*steps*len(seeds))}
    return {'schema':'V369_THREE_ARM_HELLO_LENGTH_PEER_OBSERVATION_ABLATION',
        'warning':'Not a converged benchmark. Default UavNetSim DSDV payload is a logical Python object, not verified wire serialization.',
        'seeds':list(seeds),'envs':envs,'steps':steps,
        'hello_period_s':.5,'hello_power_fixed_w':.1,
        'world_device':'cpu','learner_device':learner_device,
        'modes':[{'hello_frame_bytes':size,'actor_peer_observation_mode':observed_mode} for size,observed_mode in MODES],'runs':runs,'aggregates':totals,
        'full_training_completed':False,'cuda_network_world_parity_tested':False}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[44,55,66,77])
    p.add_argument('--envs',type=int,default=4)
    p.add_argument('--steps',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--learning-starts',type=int,default=2)
    p.add_argument('--learner-device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    data=compare_hello_frame_v369(
        seeds=tuple(a.seeds),envs=a.envs,steps=a.steps,
        batch_size=a.batch_size,learning_starts=a.learning_starts,
        learner_device=a.learner_device)
    content=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if a.output:
        if a.output.exists():
            raise ValueError('Refuse to overwrite existing evidence')
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(content)
    print(content)


if __name__=='__main__':main()
