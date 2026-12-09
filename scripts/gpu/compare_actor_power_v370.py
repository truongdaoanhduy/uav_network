#!/usr/bin/env python3
"""V370 paired-seed pilot for learnable HELLO/DATA/recipient and 60D/90D/95D Actor.

Same scenario/PHY/MAC/DSDV and HELLO frame size in both arms.
- fixed_hello_learn_data: fixed 0.100W periodic HELLO, learns XY/DATA/recipient
- learned_both: periodic HELLO still mandatory, learns XY/HELLO/DATA/recipient
This is a short training sanity check, NOT deterministic held-out evaluation
or proof of a learned routing policy after convergence.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

MODES=('fixed_hello_learn_data','learned_both')
SUM_FIELDS=('hello_packets','peer_packets','gcs_packets','gcs_max_count_gain',
            'peer_max_count_gain','mac_retries','radio_energy_j','reward_total',
            'mission_reward_total','training_updates',
            'allowed_active_peer_decisions','candidate_peer_decisions',
            'candidate_gcs_decisions','candidate_silent_decisions')
def compare_actor_power_modes_v370(*,seeds:tuple[int,...],envs:int,steps:int,
                                    batch_size:int=8,learning_starts:int=2,
                                    learner_device:str='cpu',hello_frame_bytes:int=110,
                                    epsilon:float=.3,actor_obs_mode:str='compact90'):
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError('Require at least one unique training seed')
    if not (1<=envs<=1024 and 1<=steps<=1000 and batch_size>0):
        raise ValueError('Invalid training bounds')
    if hello_frame_bytes not in (90,110):
        raise ValueError('hello_frame_bytes must be 90 or 110')
    if actor_obs_mode not in ('compact90','full95','nopeer60'):
        raise ValueError('actor_obs_mode must be compact90, full95 or nopeer60')
    if actor_obs_mode=='nopeer60' and hello_frame_bytes!=90:
        raise ValueError('nopeer60 requires HELLO90')
    runs=[]
    for seed in seeds:
        for mode in MODES:
            data=run_one_hop_cpu_v365(
                envs=envs,steps=steps,seed=seed,batch_size=batch_size,
                learning_starts=learning_starts,updates_per_step=1,
                learner_device=learner_device,hello_frame_bytes=hello_frame_bytes,
                actor_obs_mode=actor_obs_mode,
                power_mode=mode,epsilon=epsilon,
                max_learned_power_w=.5)
            if data['mac_overflow_worlds']:
                raise RuntimeError(f'Invalid MAC overflow: {seed=} {mode=}')
            assert data['actor_obs_dim']=={'compact90':90,'full95':95,'nopeer60':60}[actor_obs_mode]
            assert data['hello_power_learned']==(mode=='learned_both')
            assert data['data_power_learned'] is True
            runs.append({
                'seed':seed,'power_mode':mode,
                **{key:data[key] for key in SUM_FIELDS},
                'mean_p_hello_setting_w':data['mean_p_hello_w'],
                'mean_p_data_setting_w':data['mean_p_data_w'],
                'actor_continuous_learned_dim':data['actor_continuous_learned_dim'],
                'mac_overflow_worlds':data['mac_overflow_worlds'],
            })
    aggregate={}
    for mode in MODES:
        group=[x for x in runs if x['power_mode']==mode]
        vals={field:sum(x[field] for x in group) for field in SUM_FIELDS}
        aggregate[mode]={
            **vals,
            'mean_p_hello_setting_w':sum(x['mean_p_hello_setting_w'] for x in group)/len(group),
            'mean_p_data_setting_w':sum(x['mean_p_data_setting_w'] for x in group)/len(group),
            'gcs_gain_per_world_step':vals['gcs_max_count_gain']/(len(seeds)*envs*steps),
            'energy_j_per_world_step':vals['radio_energy_j']/(len(seeds)*envs*steps),
        }
    return {
        'profile':'V370_TWO_RF_POWER_MODES_WITH_ACTOR_OBS_ABLATION',
        'warning':'Training pilot, not convergence. Each arm learns its own trajectory and medium-load conditions.',
        'envs':envs,'steps':steps,'seeds':list(seeds),
        'hello_frame_bytes':hello_frame_bytes,
        'hello_periodic':True,'hello_period_s':.5,
        'actor_obs_mode':actor_obs_mode,
        'actor_obs_dim':{'compact90':90,'full95':95,'nopeer60':60}[actor_obs_mode],
        'world_device':'cpu','learner_device':learner_device,
        'mean_p_hello_setting_not_actual_transmitted_average':True,
        'all_training_finished':False,'heldout_evaluation_done':False,
        'cuda_network_parity_tested':False,'runs':runs,'aggregate':aggregate,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',default=[44,55,66,77])
    p.add_argument('--envs',type=int,default=4)
    p.add_argument('--steps',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--learning-starts',type=int,default=2)
    p.add_argument('--epsilon',type=float,default=.3)
    p.add_argument('--hello-frame-bytes',type=int,choices=(90,110),default=110)
    p.add_argument('--actor-obs-mode',choices=('compact90','full95','nopeer60'),default='compact90')
    p.add_argument('--learner-device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    result=compare_actor_power_modes_v370(
        seeds=tuple(a.seeds),envs=a.envs,steps=a.steps,
        batch_size=a.batch_size,learning_starts=a.learning_starts,
        learner_device=a.learner_device,
        hello_frame_bytes=a.hello_frame_bytes,epsilon=a.epsilon,
        actor_obs_mode=a.actor_obs_mode)
    data=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if a.output:
        if a.output.exists():
            raise ValueError('Refuse overwrite of comparison evidence')
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(data)
    print(data)


if __name__=='__main__':
    main()
