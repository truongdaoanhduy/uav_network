#!/usr/bin/env python3
"""V375 locked 100mW: fixed H/D, fixed HELLO+learn DATA, learn HELLO+DATA.

All modes learn movement (XY2) and one-hop recipient (8 choices).
Power limit 0.025..0.1W applies to ALL learned HELLO/DATA heads.
Both hop ACK and application E2E ACK: fixed 0.1W.
GCS DSDV HELLO: fixed 0.1W. Prior V374 0.5W only as separate ablation.
CPU Warp network; optional CUDA *learner* only; no 20K convergence claim.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

CAP=0.1
FLOOR=0.025
MODES=('fixed_both_learn_route','fixed_hello_learn_data','learned_both')
NUMERICAL_FIELDS=(
    'gcs_packets','peer_packets','gcs_max_count_gain','peer_max_count_gain',
    'hello_packets','mac_retries','ack_phy_ok','ack_phy_fail','app_e2e_acks_accepted',
    'ack_tx_airtime_us','hello_tx_airtime_us','data_tx_airtime_us',
    'uav_total_tx_airtime_us','energy_ack_tx_j','energy_hello_tx_j',
    'energy_data_tx_j','energy_rx_idle_j','energy_flight_j',
    'energy_total_battery_drain_j','radio_energy_j','reward_total',
    'mission_reward_total','training_updates','total_uav_distance_m',
    'candidate_peer_decisions','candidate_gcs_decisions','candidate_silent_decisions',
    'replay_transitions_generated',
)

def verify_100mw_run_v375(r:dict,*,mode:str,steps:int,envs:int):
    if r['power_mode']!=mode or r['max_learned_power_w']!=CAP:
        raise RuntimeError('Not a cap100 experiment')
    if r['ack_power_w']!=CAP or r['gcs_hello_power_w']!=CAP:
        raise RuntimeError('ACK/GCS-HELLO must be fixed at 100mW')
    for k in ('max_p_hello_setting_w','max_p_data_setting_w',
              'mean_p_hello_w','mean_p_data_w'):
        if not (FLOOR-1e-5<=r[k]<=CAP+1e-6):
            raise RuntimeError(f'100mW actual PHY power breached: {k}={r[k]}')
    if r['mac_overflow_worlds']:
        raise RuntimeError('Invalid MAC overflow; no metrics may be published')
    if r['training_updates']<=0 or r['replay_transitions_generated']!=steps*envs:
        raise RuntimeError('Missing actual MATD3 updates/replay transitions')
    if (mode=='fixed_both_learn_route')!=(r['actor_continuous_learned_dim']==2):
        raise RuntimeError('Fixed-both actor must train XY+recipient only')
    if (mode=='fixed_hello_learn_data')!=(r['actor_continuous_learned_dim']==3):
        raise RuntimeError('Fixed-HELLO actor must train XY+DATA+recipient')
    if (mode=='learned_both')!=(r['actor_continuous_learned_dim']==4):
        raise RuntimeError('Full actor must train XY+HELLO+DATA+recipient')
    if (r['hello_power_learned']!=(mode=='learned_both') or
        r['data_power_learned']==(mode=='fixed_both_learn_route')):
        raise RuntimeError('Actor power-head status does not match mode')
    for k in NUMERICAL_FIELDS:
        if not math.isfinite(float(r[k])):
            raise RuntimeError(f'Non-finite {k}')
    if abs(r['energy_hello_tx_j']+r['energy_data_tx_j']+
           r['energy_ack_tx_j']+r['energy_rx_idle_j']-r['radio_energy_j'])>0.05:
        raise RuntimeError('Actual HELLO+DATA+ACK+RX power not reflected in reward radio energy')
    if abs(r['energy_flight_j']+r['radio_energy_j']-r['energy_total_battery_drain_j'])>0.05:
        raise RuntimeError('Battery total not consistent with propulsion/radio')
    if mode=='fixed_hello_learn_data' and abs(r['mean_p_hello_w']-CAP)>1e-6:
        raise RuntimeError('Fixed HELLO not 100mW')
    if mode=='fixed_both_learn_route' and (abs(r['mean_p_hello_w']-CAP)>1e-6
                                          or abs(r['mean_p_data_w']-CAP)>1e-6):
        raise RuntimeError('Fixed HELLO and DATA not both 100mW')
    if mode=='learned_both' and (r['fixed_hello_power_w'] is not None or r['fixed_data_power_w'] is not None):
        raise RuntimeError('Learned both must have two trainable RF heads')
    return r

def compare_three_modes_100mw_v375(*,seeds=(44,55,66,77),envs=4,steps=40,
        batch_size=8,hello_frame_bytes=90,actor_obs_mode='nopeer60',
        learner_device='cpu',learning_starts=2,updates_per_step=1,
        max_events_per_step=16384):
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError('Unique nonempty seeds required')
    if (hello_frame_bytes,actor_obs_mode) not in ((90,'nopeer60'),(110,'compact90')):
        raise ValueError('HELLO90 requires 60D, HELLO110 requires 90D')
    if not 1<=envs<=1024 or not 1<=steps<=1000 or not 1<=batch_size or not 0<=learning_starts<steps or not 1<=updates_per_step<=100:
        raise ValueError('Invalid bounded MATD3 pilot configuration')
    if not 4096<=max_events_per_step<=32768:
        raise ValueError('Invalid matched network MAC budget')
    runs=[]
    for seed in seeds:
        for mode in MODES:
            r=run_one_hop_cpu_v365(envs=envs,steps=steps,seed=seed,
                batch_size=batch_size,learning_starts=learning_starts,
                updates_per_step=updates_per_step,
                learner_device=learner_device,power_mode=mode,
                hello_frame_bytes=hello_frame_bytes,actor_obs_mode=actor_obs_mode,
                max_learned_power_w=CAP,
                fixed_hello_w_override=CAP if mode=='fixed_hello_learn_data' else None,
                ack_power_w=CAP,gcs_hello_power_w=CAP,
                max_events_per_step=max_events_per_step)
            verify_100mw_run_v375(r,mode=mode,steps=steps,envs=envs)
            runs.append({'seed':seed,'power_mode':mode,**r})
    aggregate={}
    for mode in MODES:
        cases=[x for x in runs if x['power_mode']==mode]
        r={k:sum(x[k] for x in cases) for k in NUMERICAL_FIELDS}
        r['mean_p_hello_w']=sum(x['mean_p_hello_w'] for x in cases)/len(cases)
        r['mean_p_data_w']=sum(x['mean_p_data_w'] for x in cases)/len(cases)
        r['max_p_hello_setting_w']=max(x['max_p_hello_setting_w'] for x in cases)
        r['max_p_data_setting_w']=max(x['max_p_data_setting_w'] for x in cases)
        r['mean_training_updates_per_seed']=r['training_updates']/len(cases)
        r['flight_energy_percent']=100*r['energy_flight_j']/r['energy_total_battery_drain_j']
        r['ack_phy_success_fraction']=(r['ack_phy_ok']/(r['ack_phy_ok']+r['ack_phy_fail'])
                                       if (r['ack_phy_ok']+r['ack_phy_fail']) else None)
        aggregate[mode]=r
    return dict(schema='V375_LOCKED_100MW_ALL_RADIO_AND_THREE_TRAINABLE_ACTION_MODES',
        cap_w=CAP,min_learned_power_w=FLOOR,ack_w=CAP,gcs_hello_w=CAP,
        hello_frame_bytes=hello_frame_bytes,actor_obs_mode=actor_obs_mode,
        world_device='cpu',learner_device=learner_device,
        all_modes_learn_xy_and_recipient=True,
        modes=list(MODES),seeds=list(seeds),envs=envs,steps=steps,
        batch_size=batch_size,learning_starts=learning_starts,updates_per_step=updates_per_step,
        max_events_per_step=max_events_per_step,
        no_500mw_in_this_suite=True,
        no_full_training_or_convergence_claim=True,
        note='Same seed and scenario, but Actor trajectories and offered packets can differ by policy mode; not causal PHY-only parity.',
        runs=runs,aggregate=aggregate)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[44,55,66,77])
    p.add_argument('--envs',type=int,default=4)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--learner-device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--hello-frame-bytes',choices=(90,110),type=int,default=90)
    p.add_argument('--actor-obs-mode',choices=('nopeer60','compact90'),default='nopeer60')
    p.add_argument('--max-events-per-step',type=int,default=16384)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    x=compare_three_modes_100mw_v375(
        seeds=tuple(a.seeds),envs=a.envs,steps=a.steps,batch_size=a.batch_size,
        learner_device=a.learner_device,hello_frame_bytes=a.hello_frame_bytes,
        actor_obs_mode=a.actor_obs_mode,max_events_per_step=a.max_events_per_step)
    if a.output.exists():
        raise ValueError('Refuse overwrite of existing evidence JSON')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    for mode,v in x['aggregate'].items():
        representative=next(r for r in x['runs'] if r['power_mode']==mode)
        print(mode, 'GCS',v['gcs_packets'],'peer',v['peer_packets'],
              'MAX_GCS',v['gcs_max_count_gain'],'retry',v['mac_retries'],
              'HELLO',round(v['mean_p_hello_w'],6),
              'DATA',round(v['mean_p_data_w'],6),
              'updates',v['training_updates'],'reward',round(v['reward_total'],3),
              'batteryJ',round(v['energy_total_battery_drain_j'],3),
              'data_saturation',representative['last_loss'].get('data_power_tanh_saturation_fraction'))
    print('EVIDENCE',a.output)

if __name__=='__main__':
    main()
