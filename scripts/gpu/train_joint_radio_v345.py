#!/usr/bin/env python3
"""V345 CPU pilot: one hybrid MATD3 jointly learns XY, P_HELLO, P_DATA, DATA recipient.

Actual DSDV/802.11b PHY/MAC from V341; 8-way recipient mask from decoded HELLO.
No full training, CUDA parity or convergence claim. Learned P_DATA is
per-frame, with opt-in RX/IDLE listening energy. MAC and network ACKs stay fixed at 100mW. Does not overwrite old checkpoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import warp as wp

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]

from scripts.gpu.hello_data_experiment_v338 import _counters,_fresh_stats
from scripts.gpu.network_peer_observation_v347 import network_actor85_by_recipient_id_v347
from scripts.gpu.recipient_world_v341 import recipient_mask_v341
from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from scripts.gpu.warmup_units_v380 import (resolve_learning_starts_v380, is_warmup_v380, may_update_v380)


def _normalize_prior_power_v385(power, max_power_w:float, *, strict_host_checks:bool=True):
    # Actor sees the *executed* controllable span, not a frozen 0.5 W span.
    # Fixed-power ablations have zero-width range and no learned RF action.
    if (type(max_power_w) not in (int,float) or not np.isfinite(max_power_w)
            or not .025 <= max_power_w <= .5):
        raise ValueError('max_power_w power ceiling must be in [0.025,0.5] W')
    if strict_host_checks and not bool(torch.isfinite(power).all()):
        raise ValueError('Prior radio power must be finite')
    if max_power_w == .025:
        return torch.zeros_like(power)
    return torch.clamp(2.*(power-.025)/(max_power_w-.025)-1.,-1.,1.)


def _obs95(world,last_hello,last_data,*,max_power_w:float=.5,learner_device:str|None=None,prior_ack=None,strict_host_checks:bool=True,include_mask:bool=True):
    device=str(world.device) if learner_device is None else str(learner_device)
    o=network_actor85_by_recipient_id_v347(world,learner_device=device,strict_host_checks=strict_host_checks)
    last_hello=last_hello.to(device=device,dtype=torch.float32)
    last_data=last_data.to(device=device,dtype=torch.float32)
    # Last selected local RF powers are known *to this UAV*, not peer oracle.
    # They are part of Markov observation as normalized actions in [-1,1].
    # D5-12: ALIVE prior -1 represents a chosen minimum RF power, whereas
    # DEAD UAV RF action is undefined. Encode dead priors as neutral 0 and
    # expose the unambiguous alive bit already present in the local Actor.
    radio=wp.to_torch(world.network.data['radio_alive'])[:,:6].to(device=device)
    alive=(radio!=0).unsqueeze(-1)
    h=torch.where(alive,_normalize_prior_power_v385(last_hello,max_power_w,strict_host_checks=strict_host_checks).unsqueeze(-1),0.)
    d=torch.where(alive,_normalize_prior_power_v385(last_data,max_power_w,strict_host_checks=strict_host_checks).unsqueeze(-1),0.)
    parts=[o,h,d]
    if prior_ack is not None:
        ap=_normalize_prior_power_v385(prior_ack.to(device=device,dtype=torch.float32),max_power_w,strict_host_checks=strict_host_checks).unsqueeze(-1)
        parts.append(torch.where(alive,ap,0.))
    if include_mask:
        mask=recipient_mask_v341(world,learner_device=device)
        parts.append(mask.float())
    return torch.cat(parts,dim=-1).contiguous()


def _sample(replay, size:int, rng):
    chosen=rng.choice(len(replay),size=size,replace=False)
    return {key:torch.stack([replay[k][key] for k in chosen],0) for key in replay[0]}


def _frame_radio_energy_j_per_world(world):
    nu=int(world.network.dims.n_uav)
    n=world.network.data
    if getattr(world,'_actual_radio_v383',False) and 'step_radio_energy_j' in world.buffers:
        energy=wp.to_torch(world.buffers['step_radio_energy_j'])[:,:nu].to(torch.float32).sum(-1)
    else:
        us=wp.to_torch(n['tx_airtime'])[:,:nu].to(torch.float32)
        hu=wp.to_torch(n['hello_tx_airtime_us'])[:,:nu].to(torch.float32)
        du=wp.to_torch(n['data_tx_airtime_us'])[:,:nu].to(torch.float32)
        ack_us=torch.clamp(us-hu-du,min=0.)
        correction=(wp.to_torch(n['hello_extra_energy_j'])[:,:nu].to(torch.float32)
                    +wp.to_torch(n['data_extra_energy_j'])[:,:nu].to(torch.float32))
        if world.network.dims.ack_power_control_v392!=0:
            correction=correction+wp.to_torch(n['ack_extra_energy_j_v392'])[:,:nu].to(torch.float32)
        else:
            ack_rf=float(world.network.dims.ack_tx_power_w) or float(world.params.tx_power_w)
            correction=correction+(ack_rf-float(world.params.tx_power_w))*float(world.pa_slope)*1.e-6*ack_us
        listen=wp.to_torch(n['radio_listen_energy_j'])[:,:nu].to(torch.float32)
        energy=(us*1.e-6*float(world.pa_dc_w)+correction+listen).sum(-1)
    if str(world.device)=='cpu' and (not bool(torch.isfinite(energy).all()) or bool((energy<0).any())):
        raise RuntimeError('Invalid measured radio TX joules')
    return energy


def _reward_from_novel_gcs_evidence_v362(mission,novel_entries,peer_novel_entries,radio_energy,tries,failed=None,*,radio_idle_baseline_j=None,strict_idle_validation:bool=True):
    # V364: Both GCS and peer information credit come only from positive
    # INCREMENTS of Zhang MAX positive/negative counts. Packet PDR/stats_peer stay network metrics;
    # retaining this helper name preserves legacy GCS anti-spam regression.
    avoidable_energy=radio_energy
    if radio_idle_baseline_j is not None:
        idle=torch.as_tensor(radio_idle_baseline_j,device=radio_energy.device,dtype=radio_energy.dtype)
        if (idle.shape!=radio_energy.shape or
                (strict_idle_validation and (not bool(torch.isfinite(idle).all())
                or bool((idle<0).any())))):
            raise ValueError('radio_idle_baseline_j must be finite, nonnegative and per-world')
        # Radio idle drain is unavoidable while the UAV is alive. Penalize
        # avoidable TX/RX excess, not a constant that encourages early death.
        # Actual battery energy still includes idle draw; only reward changes.
        avoidable_energy=torch.clamp(radio_energy-idle,min=0.)
    shaping = 2.*novel_entries + .2*peer_novel_entries - 10.*avoidable_energy - .02*tries
    if failed is not None:
        shaping = torch.where(failed.to(device=mission.device) == 0,
                              shaping, torch.zeros_like(shaping))
    return mission + shaping


def run_joint_radio_cpu_v345(*,envs:int=8,steps:int=12,seed:int=44,
                       batch_size:int=16,learning_starts:int|None=None,
                       learning_starts_transitions:int|None=None,
                       updates_per_step:int=1,epsilon:float=.3,
                       radio_idle_power_w:float,radio_rx_power_w:float):
    legacy_ls, transition_ls = resolve_learning_starts_v380(
        learning_starts=learning_starts,
        learning_starts_transitions=learning_starts_transitions,legacy_default=2)
    if (transition_ls is not None and updates_per_step > 0
            and transition_ls > envs * steps):
        raise ValueError('learning_starts_transitions exceeds the number '
                         'of transitions available in this pilot')
    if envs<1 or steps<1 or steps>1000 or batch_size<1 or updates_per_step<0:
        raise ValueError('Invalid pilot parameters')
    if (not np.isfinite(radio_idle_power_w) or not np.isfinite(radio_rx_power_w)
            or radio_idle_power_w < 0 or radio_rx_power_w < radio_idle_power_w):
        raise ValueError('Invalid radio RX/IDLE power profile')
    if updates_per_step>0 and batch_size>min(4096,envs*steps):
        raise ValueError('batch_size exceeds replay capacity or available transitions')
    if not 0<=epsilon<=1:raise ValueError('Invalid epsilon')
    torch.manual_seed(seed);np.random.seed(seed)
    rng=np.random.default_rng(seed)
    world=make_radio_energy_world_v345(envs=envs,seed=seed,
         idle_power_w=radio_idle_power_w,rx_power_w=radio_rx_power_w,enabled=True)
    model=HybridMATD3V344(obs_dim=95,device='cpu',seed=seed,max_learned_power_w=.5)
    last_hello=torch.full((envs,6),.1)
    last_data=torch.full((envs,6),.1)
    replay=[];last={};counters=_counters(world)
    peer_before=world.network.data['stats_peer'].numpy().astype(np.int64).copy()
    peer_novel_before=world.network.data['peer_novel_evidence_v364'].numpy().astype(np.int64).copy()
    gcs_novel_before=world.network.data['gcs_novel_evidence_v362'].numpy().astype(np.int64).copy()
    peer_max_before=world.network.data['peer_max_gain_v364'].numpy().astype(np.int64).copy()
    gcs_max_before=world.network.data['gcs_max_gain_v364'].numpy().astype(np.int64).copy()
    sent=np.zeros(8,dtype=np.int64)
    totals={k:0 for k in ('gcs_delivered','gcs_accepted_entries','gcs_novel_evidence','gcs_offered','peer_delivered','peer_accepted_entries','peer_novel_evidence','actual_hello_packets','mac_retries')}
    hello_power_sum=data_power_sum=energy_sum=listen_energy_sum=0.;overflow=0
    cognitive_reward_sum=discovery_reward_sum=0.0
    metrics=[]
    for t in range(steps):
        obs=_obs95(world,last_hello,last_data).detach().clone()
        in_warmup = is_warmup_v380(
            vector_step=t, transitions_before=t*envs,
            legacy_steps=legacy_ls, transitions_threshold=transition_ls)
        action=model.act(obs,epsilon=1. if in_warmup else epsilon)
        cont=action['continuous'].detach().clone()
        if in_warmup:
            cont=model._project_executed_xy(torch.rand_like(cont)*2-1)
            cont*= (obs[...,9:10]>.5)
        dest=action['destination'].detach().clone()
        sent+=np.bincount(dest.numpy().ravel(),minlength=8)
        p_hello=(.025+(.5-.025)*(cont[...,2]+1.)/2.).contiguous()
        p_data=(.025+(.5-.025)*(cont[...,3]+1.)/2.).contiguous()
        world.step_radio_power(wp.from_torch(cont[...,:2].contiguous()),
                               wp.from_torch(dest.to(torch.int32).contiguous()),p_hello,p_data)
        # G08: report the Zhang Eq27/28 ACTUALLY included in each mission
        # reward used by replay. A separate V288 class existing in the repo
        # did not mean the V345 policy world invoked these kernels.
        cognition=wp.to_torch(world.buffers['v288_cognitive_bonus']).float().clone()
        discovery=wp.to_torch(world.buffers['v288_discovery_bonus']).float().clone()
        if not bool(torch.isfinite(cognition).all()) or not bool(torch.isfinite(discovery).all()):
            raise RuntimeError('Non-finite Zhang Eq27/28 reward')
        cognitive_reward_sum+=float(cognition.sum())
        discovery_reward_sum+=float(discovery.sum())
        next_obs=_obs95(world,p_hello,p_data).detach().clone()
        diff,counters=_fresh_stats(world,counters)
        peer_now=world.network.data['stats_peer'].numpy().astype(np.int64)
        delta_peer=peer_now-peer_before
        if bool((delta_peer<0).any()):raise RuntimeError('Nonmonotone peer delivery counter')
        peer_before=peer_now.copy()
        peer_novel_now=world.network.data['peer_novel_evidence_v364'].numpy().astype(np.int64)
        delta_peer_novel=peer_novel_now-peer_novel_before
        if bool((delta_peer_novel<0).any()):
            raise RuntimeError('Nonmonotone peer information credit counter')
        peer_novel_before=peer_novel_now.copy()
        gcs_novel_now=world.network.data['gcs_novel_evidence_v362'].numpy().astype(np.int64)
        delta_gcs_novel=gcs_novel_now-gcs_novel_before
        if bool((delta_gcs_novel<0).any()):
            raise RuntimeError('Nonmonotone GCS information credit counter')
        gcs_novel_before=gcs_novel_now.copy()
        peer_max_now=world.network.data['peer_max_gain_v364'].numpy().astype(np.int64)
        gcs_max_now=world.network.data['gcs_max_gain_v364'].numpy().astype(np.int64)
        delta_peer_max=peer_max_now-peer_max_before
        delta_gcs_max=gcs_max_now-gcs_max_before
        if bool((delta_peer_max<0).any()) or bool((delta_gcs_max<0).any()):
            raise RuntimeError('Nonmonotone V364 MAX gain counters')
        peer_max_before=peer_max_now.copy()
        gcs_max_before=gcs_max_now.copy()
        novel=torch.as_tensor(delta_gcs_max,dtype=torch.float32)
        peer=torch.as_tensor(delta_peer_max,dtype=torch.float32)
        tries=torch.as_tensor(diff['stats_retry'],dtype=torch.float32)
        radio_energy=_frame_radio_energy_j_per_world(world)
        mission=wp.to_torch(world.buffers['reward']).float().clone()
        # V364: Reward actual delta of GCS/peer Zhang MAX positive/negative
        # counts. Fresh but weaker peer/origin copies are
        # accepted for provenance yet have zero bonus. Packet PDR, ACK, and
        # real TX power/energy accounting remain completely separate.
        reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
              failed=wp.to_torch(world.buffers['failed']))
        terminated=wp.to_torch(world.buffers['terminated']).float().clone()
        done=wp.to_torch(world.buffers['done']).bool().clone()
        for e in range(envs):
            replay.append({'observation':obs[e], 'next_observation':next_obs[e],
                           'continuous':cont[e], 'one_hot':action['one_hot'][e],
                           'reward':reward[e], 'terminated':terminated[e]})
        if len(replay)>4096:replay=replay[-4096:]
        if may_update_v380(vector_step=t, transitions_after=(t+1)*envs,
                          legacy_steps=legacy_ls, transitions_threshold=transition_ls) and len(replay)>=batch_size:
            for _ in range(updates_per_step):
                last=model.update(_sample(replay,batch_size,rng))
                metrics.append(last)
        totals['gcs_delivered']+=int(diff['pdr_gcs_received'].sum())
        totals['gcs_accepted_entries']+=int(delta_gcs_novel.sum())
        totals['gcs_novel_evidence']+=int(delta_gcs_max.sum())
        totals['gcs_offered']+=int(diff['pdr_gcs_offered'].sum())
        totals['actual_hello_packets']+=int(diff['stats_control_generated_v312'].sum())
        totals['peer_delivered']+=int(delta_peer.sum())
        totals['peer_accepted_entries']+=int(delta_peer_novel.sum())
        totals['peer_novel_evidence']+=int(delta_peer_max.sum())
        totals['mac_retries']+=int(diff['stats_retry'].sum())
        hello_power_sum+=float(p_hello.sum())
        data_power_sum+=float(p_data.sum())
        energy_sum+=float(radio_energy.sum())
        listen_energy_sum+=float(wp.to_torch(world.network.data['radio_listen_energy_j'])[:,:6].sum())
        overflow+=int(np.count_nonzero(world.network.data['overflow'].numpy()))
        if overflow:raise RuntimeError('MAC event overflow; pilot invalid')
        if bool(done.any()):
            world.auto_reset_gpu()
            counters=_counters(world)
            peer_before=world.network.data['stats_peer'].numpy().astype(np.int64).copy()
            peer_novel_before=world.network.data['peer_novel_evidence_v364'].numpy().astype(np.int64).copy()
            gcs_novel_before=world.network.data['gcs_novel_evidence_v362'].numpy().astype(np.int64).copy()
            peer_max_before=world.network.data['peer_max_gain_v364'].numpy().astype(np.int64).copy()
            gcs_max_before=world.network.data['gcs_max_gain_v364'].numpy().astype(np.int64).copy()
        last_hello=torch.where(done[:,None],torch.full_like(p_hello,.1),p_hello).detach()
        last_data=torch.where(done[:,None],torch.full_like(p_data,.1),p_data).detach()
    losses=[float(v[key]) for v in metrics for key in ('critic_loss','actor_loss') if v.get(key) is not None]
    if not all(np.isfinite(x) for x in losses):raise RuntimeError('Nonfinite hybrid loss')
    return {
        'profile':'V364_ZHANG_EQ16_MAX_GCS_PEER_NOVEL_DS_REWARD_CPU_PILOT',
        'ds_fusion_mode':'zhang_max' if world.params.zhang_max_fusion_v364 else 'sum',
        'envs':envs,'steps':steps,'seed':seed,
        'action_schema':'xy2+p_hello1+p_data1+dest8',
        'actor_obs_dim':95,'critic_state_dim':570,'critic_joint_action_dim':72,
        'zhang_eq27_28_integrated':True,
        'zhang_cognitive_reward_total':cognitive_reward_sum,
        'zhang_discovery_reward_total':discovery_reward_sum,
        'mission_reward_semantics':'V364 Zhang Eq16 MAX separately over positive/negative cumulative counts at Actor, GCS and team Eq27/28. GCS bonus +2 and peer bonus +0.2 per positive increment of that receiver/cell max(N+) or max(N-); sending one final snapshot or progressively increasing counts gives the same cumulative information bonus. No reward for duplicate/below-MAX information. Packet PDR/ACK kept separate; real radio energy/retries penalized.',
        'scenario_altitude_m':world.params.uav_alt_m,
        'scenario_fov_radius_m':world.params.fov_radius_m,
        'scenario_vmax_mps':world.params.v_max_mps,
        'scenario_amax_mps2':world.params.a_max_mps2,
        'algorithm':'hybrid CTDE MATD3 + straight-through Gumbel-Softmax categorical; not vanilla MATD3',
        'training_updates':model.updates,'last_loss':last,
        'gcs_delivered':totals['gcs_delivered'],
        'gcs_accepted_entries':totals['gcs_accepted_entries'],
        'gcs_novel_evidence':totals['gcs_novel_evidence'],  # sum of MAX count increments (legacy key)
        'gcs_max_count_increase':totals['gcs_novel_evidence'],
        'gcs_information_reward_total':2.0*totals['gcs_novel_evidence'],
        'gcs_packet_reward_disabled_v362':True,
        'peer_accepted_entries':totals['peer_accepted_entries'],
        'peer_novel_evidence':totals['peer_novel_evidence'],  # sum of MAX count increments (legacy key)
        'peer_max_count_increase':totals['peer_novel_evidence'],
        'peer_information_reward_total':0.2*totals['peer_novel_evidence'],
        'peer_packet_reward_disabled_v364':True,
        'gcs_offered':totals['gcs_offered'],
        'peer_delivered':totals['peer_delivered'],
        'actual_hello_packets':totals['actual_hello_packets'],
        'mac_retries':totals['mac_retries'],
        'mean_hello_power_w':hello_power_sum/(envs*6*steps),
        'mean_data_power_w':data_power_sum/(envs*6*steps),
        'total_uav_radio_energy_j':energy_sum,
        'total_uav_rx_idle_energy_j':listen_energy_sum,
        'radio_idle_power_w':radio_idle_power_w,'radio_rx_power_w':radio_rx_power_w,
        'app_action_counts':{
            'silent':int(sent[0]),'to_peers':int(sent[1:7].sum()),
            'to_gcs':int(sent[7]),'non_silent':int(sent[1:].sum()),
            'by_code':[int(x) for x in sent]},
        'mac_overflow_worlds':overflow,'losses_finite':True,
        'learned_data_power':True,'radio_rx_idle_energy_accounted':True,
        'cuda_parity_tested':False,'full_20k_training_completed':False,
        'caveat':'RX time counts only successfully decoded PHY frames; failed receives/CCA are charged idle. Power values are explicit user inputs, not measured hardware; no convergence or CUDA parity claims.',
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--envs',type=int,default=8)
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--learning-starts',type=int,default=None)
    p.add_argument('--learning-starts-transitions',type=int,default=None)
    p.add_argument('--updates-per-step',type=int,default=1)
    p.add_argument('--epsilon',type=float,default=.3)
    p.add_argument('--radio-idle-power-w',type=float,required=True)
    p.add_argument('--radio-rx-power-w',type=float,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Refuse to overwrite a prior report')
    r=run_joint_radio_cpu_v345(envs=a.envs,steps=a.steps,seed=a.seed,
        batch_size=a.batch_size,learning_starts=a.learning_starts,
        learning_starts_transitions=a.learning_starts_transitions,
        updates_per_step=a.updates_per_step,epsilon=a.epsilon,
        radio_idle_power_w=a.radio_idle_power_w,radio_rx_power_w=a.radio_rx_power_w)
    a.output.write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(r,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
