#!/usr/bin/env python3
"""V376 controlled trainable-power yes/no with *minimal local observations*.

Both branches: same RF ceiling=0.1W; fixed DATA/HELLO exactly 0.1W;
learned HELLO/DATA in [0.025,0.1]W.
One-hop DSDV MAC network, app DATA/ACK, Zhang sensing/reward, replay,
two-critic hybrid MATD3 are actually executed. Still short training pilots.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
from scripts.gpu.compare_rf100_learner_v375 import (
    CAP, FLOOR, NUMERICAL_FIELDS,verify_100mw_run_v375
)
from scripts.gpu.local_power_obs_v376 import actor_obs_dim_v376

MODES=('fixed_both_learn_route','learned_both')

def compare_two_actor_obs_v376(*,seeds=(44,55,66,77),envs=4,steps=40,
    batch_size=8,learner_device='cpu',hello_frame_bytes=90,actor_obs_mode='nopeer60',
    learning_starts=2,updates_per_step=1,max_events_per_step=16384):
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError('Unique nonempty seeds required')
    if (hello_frame_bytes,actor_obs_mode) not in ((90,'nopeer60'),(110,'compact90')):
        raise ValueError('V376 HELLO90/nopeer60 or HELLO110/compact90 only')
    if not 1<=envs<=1024 or not 2<=steps<=1000 or not 1<=batch_size or not 0<=learning_starts<steps:
        raise ValueError('V376 invalid bounded training settings')
    if not 1<=updates_per_step<=100 or not 4096<=max_events_per_step<=32768:
        raise ValueError('V376 invalid update/MAC budget')
    base_dim=60 if hello_frame_bytes==90 else 90
    runs=[]
    for seed in seeds:
        for mode in MODES:
            r=run_one_hop_cpu_v365(
                envs=envs,steps=steps,seed=seed,batch_size=batch_size,
                learning_starts=learning_starts,updates_per_step=updates_per_step,
                power_mode=mode,hello_frame_bytes=hello_frame_bytes,
                actor_obs_mode=actor_obs_mode,learner_device=learner_device,
                max_learned_power_w=CAP,
                ack_power_w=CAP,gcs_hello_power_w=CAP,
                prune_fixed_power_obs_v376=True,
                max_events_per_step=max_events_per_step)
            verify_100mw_run_v375(r,mode=mode,steps=steps,envs=envs)
            expected=actor_obs_dim_v376(base_dim,mode)
            if (r['actor_obs_dim']!=expected or
                r['actor_obs_base_dim']!=base_dim or
                r['pruned_obs_dim_count']!=base_dim-expected or
                not r['prune_fixed_power_obs_v376']):
                raise RuntimeError('Actor/critic observation ABI was not compacted correctly')
            if r['actor_continuous_learned_dim']!=(2 if mode=='fixed_both_learn_route' else 4):
                raise RuntimeError('Power action head was not correctly removed/retained')
            if r['last_loss'].get('actor_loss') is None or not math.isfinite(r['last_loss']['actor_loss']):
                # Delayed MATD3 actor only updates every 2 gradient steps; the
                # FULL flow suite requires final actor update to be observed.
                if r['training_updates']%2==0:
                    raise RuntimeError('Actor loss missing after expected delayed update')
            runs.append({'seed':seed,'power_mode':mode,**r})
    aggregate={}
    for mode in MODES:
        sub=[r for r in runs if r['power_mode']==mode]
        a={k:sum(r[k] for r in sub) for k in NUMERICAL_FIELDS}
        a['mean_p_hello_w']=sum(r['mean_p_hello_w'] for r in sub)/len(sub)
        a['mean_p_data_w']=sum(r['mean_p_data_w'] for r in sub)/len(sub)
        a['max_p_hello_setting_w']=max(r['max_p_hello_setting_w'] for r in sub)
        a['max_p_data_setting_w']=max(r['max_p_data_setting_w'] for r in sub)
        a['actor_obs_dim']=sub[0]['actor_obs_dim']
        a['critic_joint_feature_dim']=6*(sub[0]['actor_obs_dim']+4+8)
        a['actor_continuous_learned_dim']=sub[0]['actor_continuous_learned_dim']
        a['flight_energy_pct']=100*a['energy_flight_j']/a['energy_total_battery_drain_j']
        a['ack_phy_success_rate']=(
            a['ack_phy_ok']/(a['ack_phy_ok']+a['ack_phy_fail'])
            if a['ack_phy_ok']+a['ack_phy_fail'] else None)
        aggregate[mode]=a
    return dict(schema='V376_REAL_TWO_MODE_LOCAL_OBS_100MW_FULL_FLOW_PILOT',
        seeds=list(seeds),envs=envs,steps=steps,
        hello_frame_bytes=hello_frame_bytes,actor_obs_mode=actor_obs_mode,
        power_ceiling_w=CAP,minimum_learned_power_w=FLOOR,
        hop_ack_w=CAP,application_e2e_ack_w=CAP,gcs_hello_w=CAP,
        base_obs_dim=base_dim,mode_order=list(MODES),
        actor_obs_when_learning=base_dim,actor_obs_without_radio_learning=base_dim-2,
        world_device='cpu',learner_device=learner_device,batch_size=batch_size,
        learning_starts=learning_starts,updates_per_step=updates_per_step,
        max_events_per_step=max_events_per_step,
        actual_rf_training=True,not_a_convergence_or_cpu_cuda_parity_claim=True,
        caveat='Movement XY and recipients remain trainable in BOTH modes; trajectories/traffic differ and do not isolate a causal PHY effect.',
        runs=runs,aggregate=aggregate)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[44,55,66,77])
    p.add_argument('--envs',type=int,default=4)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--learner-device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--hello-frame-bytes',type=int,choices=(90,110),default=90)
    p.add_argument('--actor-obs-mode',choices=('nopeer60','compact90'),default='nopeer60')
    p.add_argument('--max-events-per-step',type=int,default=16384)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=compare_two_actor_obs_v376(
        seeds=tuple(a.seeds),envs=a.envs,steps=a.steps,batch_size=a.batch_size,
        learner_device=a.learner_device,hello_frame_bytes=a.hello_frame_bytes,
        actor_obs_mode=a.actor_obs_mode,max_events_per_step=a.max_events_per_step)
    if a.output.exists():
        raise ValueError('Refusing to overwrite previous V376 evidence')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    for key,v in result['aggregate'].items():
        print(f'{key}: actor_obs={v["actor_obs_dim"]}D, critic_input={v["critic_joint_feature_dim"]}D, '
              f'actor_power_heads={v["actor_continuous_learned_dim"]-2}, '
              f'HELLO={v["mean_p_hello_w"]:.6f}W DATA={v["mean_p_data_w"]:.6f}W '
              f'GCS={v["gcs_packets"]} peer={v["peer_packets"]} '
              f'ACK_FAIL={v["ack_phy_fail"]} retry={v["mac_retries"]} '
              f'updates={v["training_updates"]} energy={v["energy_total_battery_drain_j"]:.2f}J')
    print('EVIDENCE',a.output)
if __name__=='__main__':
    main()
