#!/usr/bin/env python3
"""V339 short CPU navigation MATD3 using actual network-decoded HELLO peers.

Scientific opt-in to test sensor-to-policy wiring. Not 20K-episode training,
not joint HELLO+navigation learning (HELLO power fixed at 100 mW here).
Preserves frozen V336/V337 navigation trainers and learner physics.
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

from scripts.gpu.hello_data_experiment_v338 import make_world_params, _counters, _fresh_stats
from scripts.gpu.hello_telemetry_world_v339 import HelloTelemetryWorldV339
from scripts.gpu.network_peer_observation_v339 import network_actor85_from_world_v339
from scripts.gpu.train_fullflow_v336 import LEARNER
from uav_network.algorithms.baselines.benchmarl_matd3_network85_v339 import (
    BenchMARLMATD3Network85V339,
)
from uav_network.algorithms.configuration.loader import load_learner_config


def _sample_replay(samples:list[dict],size:int,rng):
    indices=rng.choice(len(samples),size=size,replace=False)
    return {key:torch.stack([samples[k][key] for k in indices],0)
            for key in samples[0]}


def run_network_nav_cpu(*,envs:int=8,steps:int=8,seed:int=44,
                        batch_size:int=16,learning_starts:int=2,updates_per_step:int=1):
    if envs<1 or steps<1 or steps>1000 or batch_size<1 or learning_starts<0 or updates_per_step<0:
        raise ValueError('Invalid CPU pilot hyperparameters')
    torch.manual_seed(seed);np.random.seed(seed)
    rng=np.random.default_rng(seed)
    # HELLO+pose packets cost 110B, not source-equivalent to UavNetSim HELLO90.
    params=replace(make_world_params(envs=envs,steps=steps,seed=seed),obs_schema_v2=True)
    world=HelloTelemetryWorldV339(params)
    nav=BenchMARLMATD3Network85V339(load_learner_config(LEARNER),85,510,device='cpu')
    power=torch.full((envs,6),.1,dtype=torch.float32)
    replay=[];last_update={};bad_count=0
    before=_counters(world);offered_total=delivered_total=0
    for t in range(steps):
        obs=network_actor85_from_world_v339(world).detach().clone()
        with torch.no_grad():
            action=nav.act_batch(obs,return_tensors=True)
            xy=action.continuous.detach().clone()
            if t<learning_starts:
                xy=torch.rand_like(xy)*2.-1.
                xy*= (obs[...,9:10]>0.5)
            dest=action.destination.detach().clone()
        world.step_hello_power(wp.from_torch(xy.contiguous()),
                               wp.from_torch(dest.to(torch.int32).contiguous()),power)
        new_obs=network_actor85_from_world_v339(world).detach().clone()
        reward=wp.to_torch(world.buffers['reward']).float().detach().clone()
        done=wp.to_torch(world.buffers['done']).float().detach().clone()
        # Only true terminal states block TD3 bootstrap; time-limit truncation
        # still bootstraps the next-state Q value.
        terminated=wp.to_torch(world.buffers['terminated']).float().detach().clone()
        diff,before=_fresh_stats(world,before)
        offered_total+=int(diff['pdr_gcs_offered'].sum())
        delivered_total+=int(diff['pdr_gcs_received'].sum())
        overflow=world.network.data['overflow'].numpy()
        bad_count+=int(np.count_nonzero(overflow))
        if bad_count:
            raise RuntimeError('V339 pilot hit MAC event overflow')
        for e in range(envs):
            replay.append({'observation':obs[e], 'next_observation':new_obs[e],
                'state':obs[e].flatten(), 'next_state':new_obs[e].flatten(),
                'continuous':xy[e],'reward':reward[e], 'terminated':terminated[e]})
        if len(replay)>4096:replay=replay[-4096:]
        if t>=learning_starts and len(replay)>=batch_size:
            for _ in range(updates_per_step):
                last_update=nav.update(_sample_replay(replay,batch_size,rng))
        if bool(done.bool().any().item()):
            world.auto_reset_gpu()
            before=_counters(world)
    net=world.network.data
    return {
       'profile':'V339_MATD3_NAV_HELLO110_DECODED_PEER_CPU_PILOT',
       'envs':envs,'steps':steps,'seed':seed,
       'actor_obs_dim':85,'critic_state_dim':510,
       'hello_transmitted_bytes':110,'hello_power_w_fixed':.1,
       'navigation_matd3_updates':nav.updates,
       'last_update':last_update,
       'gcs_delivered':delivered_total,
       'gcs_data_offered':offered_total,
       'active_neighbor_records':int(np.count_nonzero(net['hello_rx_at_us'].numpy()[:,:6,:6]>=0)),
       'overflow_worlds':bad_count,
       'checks':{'finite_losses':all(np.isfinite(float(x)) for x in last_update.values() if x is not None)},
       'motion_tanh_saturation':last_update.get('motion_saturation_fraction'),
       'matd3_navigation_trained_pilot':bool(nav.updates),
       'hello_power_trained_here':False,'learned_recipient':False,
       'cuda_parity_tested':False,'full_20k_training_completed':False,
       'caveat':'MATD3 XY2 receives HELLO110 decoded peer obs 85D; GCS destination rule, fixed HELLO power and short CPU pilot. Safety still modeled in world reward, not guaranteed by HELLO.',
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--envs',type=int,default=8)
    p.add_argument('--steps',type=int,default=8)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--learning-starts',type=int,default=2)
    p.add_argument('--updates-per-step',type=int,default=1)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Refusing to overwrite result')
    result=run_network_nav_cpu(envs=args.envs,steps=args.steps,seed=args.seed,
        batch_size=args.batch_size,learning_starts=args.learning_starts,
        updates_per_step=args.updates_per_step)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
