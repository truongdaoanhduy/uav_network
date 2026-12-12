#!/usr/bin/env python3
"""V371 100mW-equal-ceiling MATD3 comparison. No 500mW unfair advantage."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

MODES=('fixed_hello_learn_data','learned_both')
FIELDS=('gcs_packets','peer_packets','hello_packets',
        'hello_tx_airtime_us','data_tx_airtime_us','uav_total_tx_airtime_us',
        'gcs_max_count_gain',
        'peer_max_count_gain','mac_retries','radio_energy_j','reward_total',
        'training_updates','candidate_peer_decisions','candidate_gcs_decisions')
def compare_power_fair_v371(*,seeds=(44,55,66,77),envs=4,steps=20,batch_size=8,
    learner_device='cpu',hello_frame_bytes=90,actor_obs_mode='nopeer60'):
    if len(seeds)<1 or len(set(seeds))!=len(seeds):
        raise ValueError('Require unique nonempty seeds')
    if (hello_frame_bytes,actor_obs_mode) not in ((90,'nopeer60'),(110,'compact90')):
        raise ValueError('Use matched HELLO90/Actor60 or HELLO110/Actor90')
    runs=[]
    for seed in seeds:
        for power_mode in MODES:
            x=run_one_hop_cpu_v365(envs=envs,steps=steps,seed=seed,
                batch_size=batch_size,learning_starts=2,updates_per_step=1,
                learner_device=learner_device,hello_frame_bytes=hello_frame_bytes,
                actor_obs_mode=actor_obs_mode,power_mode=power_mode,
                max_learned_power_w=.1)
            if x['mac_overflow_worlds']:
                raise RuntimeError('MAC overflow detected')
            if x['max_p_hello_setting_w']>.100001 or x['max_p_data_setting_w']>.100001:
                raise RuntimeError('Unequal RF power cap')
            runs.append({'seed':seed,'power_mode':power_mode,
                **{k:x[k] for k in FIELDS},
                'mean_p_hello_w':x['mean_p_hello_w'],
                'mean_p_data_w':x['mean_p_data_w'],
                'max_p_hello_setting_w':x['max_p_hello_setting_w'],
                'max_p_data_setting_w':x['max_p_data_setting_w']})
    aggregate={}
    for mode in MODES:
        group=[r for r in runs if r['power_mode']==mode]
        a={k:sum(r[k] for r in group) for k in FIELDS}
        a['mean_p_hello_w']=sum(r['mean_p_hello_w'] for r in group)/len(group)
        a['mean_p_data_w']=sum(r['mean_p_data_w'] for r in group)/len(group)
        a['max_p_hello_setting_w']=max(r['max_p_hello_setting_w'] for r in group)
        a['max_p_data_setting_w']=max(r['max_p_data_setting_w'] for r in group)
        aggregate[mode]=a
    return dict(schema='V371_SAME100MW_CEILING_PAIRED_TRAINING_PILOT',
        caveat='Fair cap, not matched power-time averages; 20 steps is not convergence or holdout evaluation',
        seeds=list(seeds),envs=envs,steps=steps,world_device='cpu',learner_device=learner_device,
        hello_frame_bytes=hello_frame_bytes,actor_obs_mode=actor_obs_mode,
        max_learned_hello_w=.1,max_learned_data_w=.1,
        power_ceiling_enforced_on_learner_and_warmup=True,
        hello_periodic=True,full_training_completed=False,
        runs=runs,aggregate=aggregate)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[44,55,66,77])
    p.add_argument('--envs',type=int,default=4)
    p.add_argument('--steps',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--learner-device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--hello-frame-bytes',choices=(90,110),type=int,default=90)
    p.add_argument('--actor-obs-mode',choices=('nopeer60','compact90'),default='nopeer60')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    v=compare_power_fair_v371(seeds=tuple(a.seeds),envs=a.envs,steps=a.steps,
        batch_size=a.batch_size,learner_device=a.learner_device,
        hello_frame_bytes=a.hello_frame_bytes,actor_obs_mode=a.actor_obs_mode)
    serialized=json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if a.output:
        if a.output.exists(): raise ValueError('Refuse to overwrite evidence')
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(serialized)
    print(serialized)
if __name__=='__main__':main()
