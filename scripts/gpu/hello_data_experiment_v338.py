#!/usr/bin/env python3
"""V338 CPU evidence: learned-power HELLO alongside real sensed DS->GCS DATA.

No oracle peer states, no synthetic link/PDR reward. This is an auxiliary
power-only controller, not joint navigation or CUDA/MATD3 production training.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import torch
import warp as wp

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]

from scripts.gpu.train_fullflow_v336 import SCENARIO, canonical_network_overrides
from scripts.gpu.hello_power_world_v337 import HelloPowerWorldV337
from scripts.gpu.hello_power_observation_v337 import local_hello_obs_v337
from scripts.gpu.train_hello_power_v337 import movement_v337
from uav_network.algorithms.baselines.hello_power_matd3_v337 import (
    HelloPowerMATD3V337, HelloReplayV337, normalized_to_w,
)
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from scripts.gpu.warmup_units_v380 import (resolve_learning_starts_v380, is_warmup_v380, may_update_v380)

# Existing audited packet counters; each counter is cumulative within an episode.
COUNTERS=(
    'pdr_gcs_requested','pdr_gcs_admitted','pdr_gcs_offered','pdr_gcs_received',
    'stats_control_generated_v312','stats_gcs_delivery_delay_us_v312',
    'stats_gcs_delivery_bits_v312','stats_gcs_hops_v312',
    'stats_mac_ack','stats_e2e','stats_retry','stats_drop','stats_ttl',
)


def make_world_params(*,envs:int,steps:int,seed:int,device:str='cpu'):
    if envs<1 or steps<1 or steps>1000:
        raise ValueError('envs and steps must be positive, steps <= 1000')
    if not isinstance(device,str) or not (device=='cpu' or device=='cuda' or (device.startswith('cuda:') and device[5:].isdigit())):
        raise ValueError(f'Unsupported Warp device: {device!r}')
    return GPUWorldV80Params.from_yaml(
        SCENARIO,envs=envs,device=device,seed=seed,horizon=steps,
        **canonical_network_overrides(),zhang_force_action=True,
        zhang_reward_no_shield=True,strict_braking_terminate=False,
        emit_pooled_observation=False,hello_power_control_v337=True,
    )


def _counters(world):
    return {key:world.network.data[key].numpy().astype(np.int64).copy() for key in COUNTERS}


def _delta(old,new):
    result={key:new[key]-old[key] for key in COUNTERS}
    for key,value in result.items():
        if np.any(value<0):
            raise RuntimeError(f'Nonmonotone network counter {key}; cannot count traffic')
    return result


def _radio_tx_energy_tick(world):
    """Diagnostic decomposition of funded TX power, not idle/RX listen cost.

    Count static PA only once across concurrent 802.11 sidecar PHY ACK and
    main transmissions. Match validate_radio_energy_v383's per-step policy.
    """
    s=world.network.data
    d=world.network.dims
    n=int(d.n_uav)
    all_us=s['tx_airtime'].numpy()[:,:n].astype(np.int64)
    hello_us=s['hello_tx_airtime_us'].numpy()[:,:n].astype(np.int64)
    data_us=s['data_tx_airtime_us'].numpy()[:,:n].astype(np.int64)
    ack_us=all_us-hello_us-data_us
    if (np.any(all_us<0) or np.any(hello_us<0) or np.any(data_us<0)
            or np.any(ack_us<0)):
        raise RuntimeError('Invalid radio TX airtime partition')
    pa=float(world.pa_dc_w)
    slope=float(world.pa_slope)
    power=s['tx_power_current'].numpy().astype(np.float64)
    if power.shape!=(world.envs,):
        raise RuntimeError('Live RF power shape mismatch in TX diagnostic')
    base=pa*all_us.astype(np.float64)*1.e-6
    hello=pa*hello_us.astype(np.float64)*1.e-6
    if d.hello_power_control!=0:
        hello+=s['hello_extra_energy_j'].numpy()[:,:n].astype(np.float64)
        base+=s['hello_extra_energy_j'].numpy()[:,:n].astype(np.float64)
    if d.data_power_control!=0:
        base+=s['data_extra_energy_j'].numpy()[:,:n].astype(np.float64)
    if d.ack_power_control_v392!=0:
        base+=s['ack_extra_energy_j_v392'].numpy()[:,:n].astype(np.float64)
    else:
        ack_w=float(d.ack_tx_power_w)
        if ack_w>0.:
            base+=(ack_w-power[:,None])*slope*ack_us.astype(np.float64)*1.e-6
    if d.route_mode==2:
        union_us=s['tx_union_airtime_us_v388'].numpy()[:,:n].astype(np.int64)
        if (np.any(union_us<0) or np.any(union_us>all_us)):
            raise RuntimeError('Invalid TX union airtime in diagnostic')
        extra_overlap=np.where(union_us>0,all_us-union_us,0)
        pa_static=np.maximum(0.,pa-slope*power[:,None])
        base-=pa_static*extra_overlap.astype(np.float64)*1.e-6
    total=float(base.sum())
    hello_total=float(hello.sum())
    # PA overlap reduction may consume part of a nominal HELLO contribution.
    # This is a diagnostic partition; the SUM must match funded TX joules.
    data_ack=total-hello_total
    if not np.isfinite(total) or total < -1e-7 or not np.isfinite(data_ack) or data_ack < -1e-7:
        raise RuntimeError('Non-finite or negative radio TX energy diagnostic')
    return hello_total,data_ack


def _last_gcs_age(world):
    s=world.network.data
    gen=s['gcs_latest'].numpy().astype(np.int64)
    now=s['now'].numpy().astype(np.int64)
    epoch=s['mission_epoch_us'].numpy().astype(np.int64)
    valid=gen>=0
    ages=np.maximum(0,(now-epoch)[:,None]/1e6-gen)
    return int(valid.sum()),float(ages[valid].mean()) if np.any(valid) else None


def _fresh_stats(world, counters):
    current=_counters(world)
    change=_delta(counters,current)
    return change,current


def _empty_stats():
    return dict.fromkeys(COUNTERS,0)


def _power_from_controller(policy,obs,envs:int):
    if isinstance(policy,(float,int)):
        power=float(policy)
        if not (.025<=power<=.5) or not np.isfinite(power):
            raise ValueError('controller power must be finite and in [0.025,0.5] W')
        return torch.full((envs,6),power,dtype=torch.float32,device=obs.device)
    if not hasattr(policy,'act'):
        raise ValueError('controller must be a fixed power or V337 policy')
    return normalized_to_w(policy.act(obs,deterministic=True))


def _summarize(stats,*,envs,steps,hello_j,data_j,link_count,avg_p,world):
    offered=int(stats['pdr_gcs_offered']);delivered=int(stats['pdr_gcs_received'])
    if delivered>offered:
        raise RuntimeError('Data delivered more times than generated')
    received_cells,age=_last_gcs_age(world)
    invalid=world.network.data['pdr_invalid'].numpy()
    overflow=world.network.data['overflow'].numpy()
    if np.any(overflow):
        raise RuntimeError('Network MAC event budget exceeded (overflow)')
    return {
        'envs':envs,'steps':steps,'data_source':'actual sensed DS ledger / Warp queue',
        'hello_tx_power_mean_w':avg_p,'hello_generated':int(stats['stats_control_generated_v312']),
        'last_direct_neighbor_links':int(link_count),
        'gcs_requested':int(stats['pdr_gcs_requested']),
        'gcs_admitted':int(stats['pdr_gcs_admitted']),
        'gcs_offered':offered,'gcs_delivered':delivered,
        'pdr_percent_at_cutoff':100.0*delivered/offered if offered else None,
        'pdr_is_matured':False,  # cutoff is not proof that every 10s cohort matured
        'window_goodput_kbps':float(stats['stats_gcs_delivery_bits_v312'])/(envs*steps)/1000.,
        'mean_gcs_e2e_delay_ms':float(stats['stats_gcs_delivery_delay_us_v312'])/(delivered*1000.) if delivered else None,
        'mean_forward_hops':float(stats['stats_gcs_hops_v312'])/delivered if delivered else None,
        'gcs_known_cells_at_end':received_cells,
        'gcs_known_cell_mean_age_s_at_end':age,
        'mac_ack_count':int(stats['stats_mac_ack']),
        'network_ack_count':int(stats['stats_e2e']),
        'mac_retries':int(stats['stats_retry']),'mac_drops':int(stats['stats_drop']),
        'ttl_expired':int(stats['stats_ttl']),
        'hello_tx_energy_j':hello_j,
        'data_and_ack_tx_energy_j':data_j,
        'total_uav_radio_tx_energy_j':hello_j+data_j,
        'rx_idle_energy_accounted':False,
        'overflow_worlds':int(np.count_nonzero(overflow)),
        'pdr_invalid_worlds':int(np.count_nonzero(np.any(invalid!=0,axis=1))),
        'caveat':('Packet-offer PDR sampled at cutoff; unfinished 10s TTL cohorts are censored. '
                  'Airtime counts UAV TX only; radio RX/IDLE not modeled. '
                  'Mean AoI includes only GCS-known cells, not unobserved locations.'),
    }


def run_traffic_rollout(params,controller,*,steps:int,motion_mode:str='patrol',data_mode:str='gcs'):
    if steps<1 or steps>params.horizon:
        raise ValueError('steps must be in [1,horizon]')
    if data_mode not in ('gcs','silent'):
        raise ValueError('data_mode must be gcs or silent')
    if motion_mode not in ('patrol','stationary'):
        raise ValueError('Invalid motion_mode')
    # Validate before allocating a world, to fail without mutation.
    if isinstance(controller,(float,int)) and not (np.isfinite(controller) and .025<=controller<=.5):
        raise ValueError('controller power must be finite within [0.025,0.5] W')
    world=HelloPowerWorldV337(params)
    xy=wp.zeros((params.envs,6,2),dtype=wp.float32,device=world.device)
    dest=wp.full((params.envs,6),1 if data_mode=='gcs' else 0,
                 dtype=wp.int32,device=world.device)
    previous=torch.full((params.envs,6),.1,device=world.device)
    totals=_empty_stats();before=_counters(world)
    hello_j=data_j=power_sum=0.;links=0
    for _ in range(steps):
        obs,_=local_hello_obs_v337(world,previous)
        power=_power_from_controller(controller,obs,params.envs)
        world.step_hello_power(movement_v337(world,motion_mode,xy),dest,power)
        change,before=_fresh_stats(world,before)
        for key in COUNTERS:totals[key]+=int(change[key].sum())
        eh,ed=_radio_tx_energy_tick(world)
        hello_j+=eh;data_j+=ed;power_sum+=float(power.sum().item())
        _,direct=local_hello_obs_v337(world,power)
        links=int(direct.sum().item())
        done=wp.to_torch(world.buffers['done']).bool()
        if bool(done.any().item()):
            # Aggregate counters before reset, then start new differential epoch.
            world.auto_reset_gpu()
            before=_counters(world)
        previous=torch.where(done[:,None],torch.full_like(power,.1),power).detach()
    return _summarize(totals,envs=params.envs,steps=steps,
        hello_j=hello_j,data_j=data_j,link_count=links,
        avg_p=power_sum/(params.envs*6*steps),world=world)


def train_with_real_data(*,envs:int=8,steps:int=16,seed:int=44,
                         batch_size:int=32,learning_starts:int|None=None,
                         learning_starts_transitions:int|None=None,
                         updates_per_step:int=2,motion_mode:str='patrol'):
    legacy_ls, transition_ls = resolve_learning_starts_v380(
        learning_starts=learning_starts,
        learning_starts_transitions=learning_starts_transitions,legacy_default=4)
    if (transition_ls is not None and updates_per_step > 0
            and transition_ls > envs * steps):
        raise ValueError('learning_starts_transitions exceeds the number '
                         'of transitions available in this pilot')
    if batch_size<1 or updates_per_step<0:
        raise ValueError('invalid training hyperparameters')
    torch.manual_seed(seed);np.random.seed(seed)
    params=make_world_params(envs=envs,steps=steps,seed=seed)
    world=HelloPowerWorldV337(params)
    learner=HelloPowerMATD3V337(16,device='cpu',seed=seed)
    replay=HelloReplayV337(capacity=max(4096,batch_size*2))
    xy=wp.zeros((envs,6,2),dtype=wp.float32,device='cpu')
    dest=wp.ones((envs,6),dtype=wp.int32,device='cpu')
    last_power=torch.full((envs,6),.1)
    before=_counters(world)
    stats=_empty_stats();eh_total=ed_total=0.;last_update={}
    for t in range(steps):
        obs,links_before=local_hello_obs_v337(world,last_power)
        in_warmup = is_warmup_v380(
            vector_step=t, transitions_before=t*envs,
            legacy_steps=legacy_ls, transitions_threshold=transition_ls)
        raw=(torch.rand((envs,6))*2-1) if in_warmup else learner.act(obs,noise_std=.15)
        power=normalized_to_w(raw)
        world.step_hello_power(movement_v337(world,motion_mode,xy),dest,power)
        change,before=_fresh_stats(world,before)
        for key in COUNTERS:stats[key]+=int(change[key].sum())
        eh,ed=_radio_tx_energy_tick(world)
        eh_total+=eh;ed_total+=ed
        new_obs,links_after=local_hello_obs_v337(world,power)
        # Data arrival feedback comes only from actual decoded network packets.
        # TD3 actor is decentralized; centralized training reward may use GCS success.
        gained=(links_after & ~links_before).sum((1,2)).float()
        stable=links_after.sum((1,2)).float()
        # Energy is per-world and per-step; never subtract 1 second of constant TX.
        air=wp.to_torch(world.network.data['tx_airtime'])[:,:6].float()*1e-6
        extra=wp.to_torch(world.network.data['hello_extra_energy_j'])[:,:6]
        radio_energy=(air+extra).sum(-1)
        delivered=torch.as_tensor(change['pdr_gcs_received'],dtype=torch.float32)
        retries=torch.as_tensor(change['stats_retry'],dtype=torch.float32)
        reward=gained+.05*stable+2.*delivered-50.*radio_energy-.02*retries
        done=wp.to_torch(world.buffers['done']).bool()
        for e in range(envs):
            replay.add(obs[e],raw[e],reward[e],new_obs[e],done[e].float())
        if may_update_v380(vector_step=t, transitions_after=(t+1)*envs,
                          legacy_steps=legacy_ls, transitions_threshold=transition_ls) and len(replay.samples)>=batch_size:
            for _ in range(updates_per_step):
                last_update=learner.update(*replay.sample(batch_size))
        if bool(done.any().item()):
            world.auto_reset_gpu();before=_counters(world)
        last_power=torch.where(done[:,None],torch.full_like(power,.1),power).detach()
    compare_params=replace(params,seed=seed+999)
    evaluated={name:run_traffic_rollout(compare_params,controller,steps=max(8,min(steps,32)),
        motion_mode=motion_mode,data_mode='gcs') for name,controller in (
        ('fixed_25mw',.025),('fixed_100mw',.1),('fixed_500mw',.5),('learned_td3',learner),
    )}
    return {'profile':'V338_AUX_HELLO_POWER_WITH_REAL_DS_DATA','seed':seed,
            'device':'cpu','motion_mode':motion_mode,'envs':envs,'steps':steps,
            'training_gcs_offered':int(stats['pdr_gcs_offered']),
            'training_gcs_delivered':int(stats['pdr_gcs_received']),
            'training_hello_tx_energy_j':eh_total,
            'training_data_ack_tx_energy_j':ed_total,
            'training_updates':learner.updates,'last_update':last_update,
            'heldout_seed':seed+999,'heldout_controllers':evaluated,
            'not_joint_navigation_matd3':True,'cuda_parity_tested':False,
            'not_full_20k_training':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--envs',type=int,default=8)
    parser.add_argument('--steps',type=int,default=16)
    parser.add_argument('--seed',type=int,default=44)
    parser.add_argument('--motion-mode',choices=('stationary','patrol'),default='patrol')
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--learning-starts',type=int,default=None)
    parser.add_argument('--learning-starts-transitions',type=int,default=None)
    parser.add_argument('--updates-per-step',type=int,default=2)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Refuse to overwrite an existing report')
    record=train_with_real_data(envs=args.envs,steps=args.steps,seed=args.seed,
        motion_mode=args.motion_mode,batch_size=args.batch_size,
        learning_starts=args.learning_starts,
        learning_starts_transitions=args.learning_starts_transitions,
        updates_per_step=args.updates_per_step)
    args.output.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(record,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
