#!/usr/bin/env python3
"""V337 isolated trainable HELLO-power TD3 experiment; no CUDA spending by default.

Learn independent 25..500mW HELLO Ptx per UAV from local DSDV data.
DATA/ACK remain 100mW. Original 100m flight/DS/navigation YAML from V336
is frozen. Motion is either stationary or a deterministic waypoint patrol for
causal comparisons; this is NOT joint MATD3 navigation training.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
import warp as wp
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.train_fullflow_v336 import SCENARIO,canonical_network_overrides
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from scripts.gpu.hello_power_world_v337 import HelloPowerWorldV337
from scripts.gpu.hello_power_observation_v337 import local_hello_obs_v337
from uav_network.algorithms.baselines.hello_power_matd3_v337 import HelloPowerMATD3V337,HelloReplayV337,normalized_to_w



# Fixed experimental waypoint patrol; no path-planning model, target truth,
# peer positions or other oracle is fed to the learned HELLO-power actor.
_PATROL_WAYPOINTS=((250.,250.),(450.,100.),(700.,200.),
                   (250.,650.),(550.,550.),(800.,800.))


def movement_v337(world,mode:str,stationary):
    if mode=='stationary':return stationary
    if mode!='patrol':raise ValueError('motion_mode must be stationary or patrol')
    positions=wp.to_torch(world.buffers['positions'])[:,:6,:2]
    velocity=wp.to_torch(world.buffers['velocities'])[:,:6,:2]
    targets=torch.tensor(_PATROL_WAYPOINTS,dtype=torch.float32,device=positions.device).unsqueeze(0)
    error=targets-positions
    desired=40.0*error/torch.linalg.vector_norm(error,dim=-1,keepdim=True).clamp_min(1e-6)
    desired=torch.where(torch.linalg.vector_norm(error,dim=-1,keepdim=True)>12.,desired,torch.zeros_like(desired))
    delta=desired-velocity
    delta=delta*torch.clamp(8.0/torch.linalg.vector_norm(delta,dim=-1,keepdim=True).clamp_min(1e-6),max=1.)
    # Zhang force controls: accel vector magnitude <=8m/s², normalized <=1.
    return wp.from_torch((delta/8.).contiguous())


def evaluate_power_policy(*,world_params,policy,envs:int,steps:int=8,motion_mode:str='stationary'):
    """Identical seed/scenario for low/base/high/learned; NOT a trained-policy benchmark."""
    w=HelloPowerWorldV337(world_params)
    xy=wp.zeros((envs,6,2),dtype=wp.float32,device=w.device)
    dest=wp.zeros((envs,6),dtype=wp.int32,device=w.device)
    prev=torch.full((envs,6),.1,device=w.device)
    total_energy=0.;links_now=0;new_links=0
    for t in range(steps):
        obs,before=local_hello_obs_v337(w,prev)
        if isinstance(policy,float):
            selected=torch.full((envs,6),policy,dtype=torch.float32,device=w.device)
        else:
            selected=normalized_to_w(policy.act(obs,deterministic=True))
        w.step_hello_power(movement_v337(w,motion_mode,xy),dest,selected)
        _,after=local_hello_obs_v337(w,selected)
        new_links+=int((after&~before).sum().item())
        links_now=int(after.sum().item())
        airtime=wp.to_torch(w.network.data['hello_tx_airtime_us'])[:,:6].float()*1e-6
        extra=wp.to_torch(w.network.data['hello_extra_energy_j'])[:,:6]
        total_energy+=float((airtime+extra).sum().item())
        done=wp.to_torch(w.buffers['done']).bool()
        if bool(done.any().item()):w.auto_reset_gpu()
        prev=torch.where(done[:,None],torch.full_like(selected,.1),selected).detach()
    return dict(total_new_links=new_links,final_direct_links=links_now,
                hello_tx_energy_j=total_energy,
                hello_tx_energy_j_per_uav_step=total_energy/(envs*6*steps))


def train(*,envs=8,steps=15,device='cpu',seed=44,batch_size=64,learning_starts=8,updates_per_step=1,motion_mode='stationary'):
    if steps<1 or envs<1:raise ValueError('envs and steps must be positive')
    if motion_mode not in ('stationary','patrol'):raise ValueError('Unknown motion mode')
    torch.manual_seed(seed);np.random.seed(seed)
    params=GPUWorldV80Params.from_yaml(
        SCENARIO,envs=envs,device=device,seed=seed,
        **canonical_network_overrides(),zhang_force_action=True,
        zhang_reward_no_shield=True,strict_braking_terminate=False,
        emit_pooled_observation=False,hello_power_control_v337=True)
    world=HelloPowerWorldV337(params)
    actor=HelloPowerMATD3V337(16,device=device,seed=seed)
    replay=HelloReplayV337(capacity=4096)
    zeros=wp.zeros((envs,6,2),dtype=wp.float32,device=device)
    silent=wp.zeros((envs,6),dtype=wp.int32,device=device)
    previous_power=torch.full((envs,6),.1,device=device)
    last_update={}
    total_reward=0.
    new_links_total=0
    power_total=0.
    hello_airtime_s=0.
    actual_radio_j=0.
    expired_count=0
    for t in range(steps):
        obs,link_before=local_hello_obs_v337(world,previous_power)
        if t<learning_starts:
            a=(torch.rand((envs,6),device=device)*2.-1.)
        else:a=actor.act(obs,noise_std=.15)
        power=normalized_to_w(a)
        world.step_hello_power(movement_v337(world,motion_mode,zeros),silent,power)
        new_obs,link_after=local_hello_obs_v337(world,power)
        newly=(link_after&~link_before).sum((1,2)).float()
        stable=link_after.sum((1,2)).float()
        air=wp.to_torch(world.network.data['hello_tx_airtime_us'])[:,:6].float()*1e-6
        extra=wp.to_torch(world.network.data['hello_extra_energy_j'])[:,:6]
        # Absolute HELLO electrical TX energy = baseline 1W*airtime + exact delta.
        radio_j=(air+extra).sum(-1)
        # Reward gives connectivity first, while incentivizing less HELLO energy.
        reward=1.0*newly+0.05*stable-50.0*radio_j
        done=wp.to_torch(world.buffers['done']).bool()
        for e in range(envs):
            replay.add(obs[e],a[e],reward[e],new_obs[e],done[e].float())
        if t>=learning_starts and len(replay.samples)>=batch_size:
            for _ in range(updates_per_step):
                last_update=actor.update(*replay.sample(batch_size))
        total_reward+=float(reward.sum().item())
        new_links_total+=int(newly.sum().item())
        power_total+=float(power.sum().item())
        hello_airtime_s+=float(air.sum().item())
        actual_radio_j+=float(radio_j.sum().item())
        expired_count+=int(done.sum().item())
        if bool(done.any().item()):world.auto_reset_gpu()
        previous_power=torch.where(done[:,None],torch.full_like(power,.1),power).detach()
    final_obs,final_links=local_hello_obs_v337(world,previous_power)
    final_power=normalized_to_w(actor.act(final_obs,deterministic=True))
    # Fair *descriptive* fixed-seed ablation after training: no checkpoint.
    # Use same initial geometry/seed for all policies, and a held-out seed.
    from dataclasses import replace
    eval_params=replace(params,seed=seed+999)
    comparisons={
        name:evaluate_power_policy(world_params=eval_params,policy=controller,envs=envs,steps=max(8,min(steps,32)),motion_mode=motion_mode)
        for name,controller in [('fixed_25mw',.025),('fixed_100mw',.10),('fixed_500mw',.50),('learned_td3',actor)]
    }
    return dict(profile='V337_AUX_TD3_HELLO_POWER_PILOT',envs=envs,steps=steps,device=device,motion_mode=motion_mode,
         learned_hello_tx_power=True,fixed_data_ack_power_w=.1,hello_interval_s=.5,
         sensor_hello_bytes=90,hello_power_range_w=[.025,.5],
         actor_obs_dim=16,actor_output_dim=1,team_critic_twins=2,
         new_direct_neighbor_links=new_links_total,
         mean_power_w=power_total/(envs*6*steps),
         final_greedy_mean_power_w=float(final_power.mean().item()),
         hello_airtime_s_total=hello_airtime_s,
         actual_hello_radio_energy_j_total=actual_radio_j,
         reward_mean=total_reward/(envs*steps),terminated_or_truncated=expired_count,
         replay_size=len(replay.samples),updates=actor.updates,
         final_link_count=int(final_links.sum().item()),last_update=last_update,
         heldout_paired_seed=seed+999,heldout_evaluation=comparisons,
         caveats=['CPU scientific prototype, not CUDA parity','Power/head only; navigation not learned, fixed deterministic motion',
                  'Single tick power choice snapshots at each actual HELLO frame',
                  'Original V336 unchanged; do not label joint navigation MATD3'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--envs',type=int,default=8)
    p.add_argument('--steps',type=int,default=15)
    p.add_argument('--device',default='cpu')
    p.add_argument('--motion-mode',choices=('stationary','patrol'),default='stationary')
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--learning-starts',type=int,default=8)
    p.add_argument('--updates-per-step',type=int,default=1)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Refuse to overwrite experiment report')
    record=train(envs=args.envs,steps=args.steps,device=args.device,seed=args.seed,
        batch_size=args.batch_size,learning_starts=args.learning_starts,
        updates_per_step=args.updates_per_step,motion_mode=args.motion_mode)
    args.output.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(record,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
