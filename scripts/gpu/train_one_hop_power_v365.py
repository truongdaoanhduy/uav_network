#!/usr/bin/env python3
"""V407 Neighbor82 source; full historical design notes in docs/V407_MIGRATED_CODE_HEADER_NOTES.md."""
from __future__ import annotations

from pathlib import Path
import sys
# Match the V364 runner: direct `python scripts/gpu/...py` must work without
# an externally supplied PYTHONPATH; source modules are resolved locally.
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import numpy as np
import torch
import warp as wp
from zhang_xue.gpu.mission_v80_runtime_env_v395 import motion_ablation_snapshot_for_contract_v395
from scripts.gpu.hello_data_experiment_v338 import _counters,_fresh_stats
from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362
from scripts.gpu.one_hop_energy_stats_v388 import post_preflight_active_v388,accumulate_energy_stats_v388
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,hop_observation95_v365,hop_mask_v365
from scripts.gpu.compact_actor_obs_v370 import compact_peer_distance_v370,compact_no_peer_v370
from scripts.gpu.local_power_obs_v376 import actor_obs_dim_v376,prune_fixed_radio_obs_v376
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from uav_network.algorithms.core.one_hop_replay_v383 import JointTensorReplayV383
from scripts.gpu.effective_runtime_manifest_v378 import make_effective_manifest_v378
from scripts.gpu.one_hop_episode_metrics_v383 import new_episode_state, capture_completed_episodes, episode_summary
from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386,funded_idle_baseline_v386
from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387
from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393, coefficients_v393
from scripts.gpu.one_hop_metrics_v387 import powered_sample_v387,mean_active_power_v387,accumulate_neighbor82_completed_v387
from scripts.gpu.one_hop_final_metrics_v392 import build_final_one_hop_metrics_v392
from scripts.gpu.one_hop_checkpoint_v383 import training_contract, save_one_hop_checkpoint, restore_one_hop_checkpoint
from scripts.gpu.warmup_units_v380 import (resolve_learning_starts_v380, is_warmup_v380, may_update_v380)
P_MIN=.025
P_MAX=.5
POWER_REF=.1

from scripts.gpu.one_hop_action_units_v383 import normalized_power_w_v365, mask_actor_peer_telemetry_v369, resolve_torch_device_v395

def run_one_hop_cpu_v365(*,envs:int=8,steps:int=12,seed:int=44,batch_size:int=16,
     learning_starts:int|None=None,learning_starts_transitions:int|None=None,
     updates_per_step:int=1,epsilon:float=.3,
     power_mode:str='learned_both',idle_power_w:float=.2,rx_power_w:float=.25,
     learner_device:str='cpu',world_device:str='cpu',replay_device:str|None=None,
     strict_host_checks:bool|None=None,hello_frame_bytes:int=110,
     peer_observation_mode:str='auto',actor_obs_mode:str='full95',
     max_learned_power_w:float=.1,fixed_hello_w_override:float|None=None,
     ack_power_w:float=0.1,ack_power_mode:str='fixed',
     reward_information_mode_v393:str='auto',
     reward_local_weight_v394:float|None=None,reward_gcs_weight_v394:float|None=None,
     accel_energy_optin_v393:bool=False,max_events_per_step:int|None=None,
     gcs_hello_power_w:float=.1,
     prune_fixed_power_obs_v376:bool=False,
     neighbor82_v377:bool=False,dsdv_anti_farm_v394:bool=False,
     replay_capacity:int=500_000,
     checkpoint_path:Path|str|None=None,resume_path:Path|str|None=None,
     checkpoint_interval:int=0,stop_after_steps:int|None=None,
     dsdv_app_ack_priority_v388:bool=False,coalesce_queued_app_ack_v388:bool=False):
    if type(checkpoint_interval) is not int or checkpoint_interval<0:
        raise ValueError('checkpoint_interval must be a nonnegative integer')
    if checkpoint_interval and checkpoint_path is None:
        raise ValueError('checkpoint_interval requires checkpoint_path')
    if stop_after_steps is not None and (type(stop_after_steps) is not int or stop_after_steps<1):
        raise ValueError('stop_after_steps must be a positive integer')
    if type(dsdv_anti_farm_v394) is not bool:
        raise ValueError('dsdv_anti_farm_v394 must be bool')
    if dsdv_anti_farm_v394 and (neighbor82_v377 or hello_frame_bytes not in (90,110)):
        raise ValueError('dsdv anti-farm requires HELLO90/110 and DSDV')
    if type(accel_energy_optin_v393) is not bool:
        raise ValueError('accel_energy_optin_v393 must be bool')
    if reward_information_mode_v393=='auto':
        reward_information_mode_v393=('gcs_c3_strict_v401' if neighbor82_v377 else 'zhang_oracle_v392')
    reward_local_coefficient_v394,reward_gcs_coefficient_v394=coefficients_v393(
        reward_information_mode_v393,reward_local_weight_v394,reward_gcs_weight_v394)
    if reward_information_mode_v393!='zhang_oracle_v392' and not neighbor82_v377:
        raise ValueError('V393 GCS-based reward objective requires Neighbor82')
    if ack_power_mode not in ('fixed','learned'):
        raise ValueError('ack_power_mode must be fixed or learned')
    if ack_power_mode=='learned' and (not neighbor82_v377 or power_mode!='learned_both'
            or max_learned_power_w!=.1 or ack_power_w!=.1):
        raise ValueError('V392 ACK learning only supports Neighbor82 learned_both, 100mW ceiling and ACK reference')
    if type(ack_power_w) not in (int,float) or not np.isfinite(ack_power_w) or not .025<=ack_power_w<=.5:
        raise ValueError('ack_power_w must be in [0.025,0.5] W')
    if type(gcs_hello_power_w) not in (int,float) or not np.isfinite(gcs_hello_power_w) or not .025<=gcs_hello_power_w<=.5:
        raise ValueError('gcs_hello_power_w must be in [0.025,0.5] W')
    if fixed_hello_w_override is not None and (
        power_mode!='fixed_hello_learn_data' or not isinstance(fixed_hello_w_override,(float,int))
        or not np.isfinite(fixed_hello_w_override)
        or not P_MIN<=fixed_hello_w_override<=max_learned_power_w):
        raise ValueError('fixed_hello_w_override requires fixed-HELLO mode and valid RF cap')
    if not isinstance(max_learned_power_w,(int,float)) or not np.isfinite(max_learned_power_w) or not P_MIN<max_learned_power_w<=(POWER_REF if neighbor82_v377 else P_MAX):
        raise ValueError('Neighbor82 RF ceiling is 0.1 W; legacy max_learned_power_w must be in (0.025,0.5]')
    if prune_fixed_power_obs_v376 and (
        max_learned_power_w!=POWER_REF or ack_power_w!=POWER_REF or
        gcs_hello_power_w!=POWER_REF or
        (fixed_hello_w_override is not None and fixed_hello_w_override!=POWER_REF)):
        # Critical for true information equivalence: reset initializes
        # previous RF powers to 0.1W. If the fixed power were 0.5W
        # those previous-power observations are NOT constant at the
        # first step. The optimized ABI is only valid for fixed 0.1W.
        raise ValueError('V376 compact fixed-power observation requires all RF control/reference at 0.1 W')
    if actor_obs_mode not in ('full95','compact90','nopeer60'):
        raise ValueError('actor_obs_mode must be full95, compact90 or nopeer60')
    if actor_obs_mode=='nopeer60' and hello_frame_bytes!=90:
        raise ValueError('nopeer60 requires DSDV90 without peer telemetry')
    if type(neighbor82_v377) is not bool or (hello_frame_bytes==82)!=neighbor82_v377:
        raise ValueError('V377 82B Neighbor Table must be explicitly enabled only with 82B frame')
    if neighbor82_v377 and actor_obs_mode=='nopeer60':
        raise ValueError('Neighbor82 carries peer pose and requires 90/95D observed schema')
    actor_obs_base_dim={'full95':95,'compact90':90,'nopeer60':60}[actor_obs_mode]
    if type(prune_fixed_power_obs_v376) is not bool:
        raise ValueError('prune_fixed_power_obs_v376 must be bool')
    if prune_fixed_power_obs_v376 and power_mode=='fixed_100mw':
        raise ValueError('V376 cannot prune a legacy eval-only actor with unfixed RF heads')
    actor_obs_dim=(actor_obs_dim_v376(actor_obs_base_dim,power_mode)
        if prune_fixed_power_obs_v376 else actor_obs_base_dim)+int(ack_power_mode=='learned')
    if type(hello_frame_bytes) is not int or hello_frame_bytes not in (82,90,110):
        raise ValueError('hello_frame_bytes must be 82,90,110')
    if peer_observation_mode not in ('auto','decoded','unknown'):
        raise ValueError('peer_observation_mode must be auto, decoded or unknown')
    observed_mode=('unknown' if hello_frame_bytes==90 else 'decoded'
                   ) if peer_observation_mode=='auto' else peer_observation_mode
    if hello_frame_bytes==90 and observed_mode!='unknown':
        raise ValueError('Cannot decode 20B peer pose from DSDV HELLO90')
    if type(envs) is not int or not 1<=envs<=1024 or type(steps) is not int or steps<1:
        raise ValueError('CPU envs must be integer [1,1024] and steps a positive integer')
    if type(replay_capacity) is not int or replay_capacity<1:
        raise ValueError('replay_capacity must be a positive integer')
    if type(batch_size) is not int or type(updates_per_step) is not int:
        raise ValueError('batch_size and updates_per_step must be integers')
    legacy_ls, transition_ls = resolve_learning_starts_v380(
        learning_starts=learning_starts,
        learning_starts_transitions=learning_starts_transitions,legacy_default=2)
    if (transition_ls is not None and updates_per_step > 0
            and transition_ls > envs * steps):
        raise ValueError('learning_starts_transitions exceeds the number '
                         'of transitions available in this pilot')
    if batch_size<1 or updates_per_step<0 or not 0<=epsilon<=1:
        raise ValueError('Invalid hybrid training parameters')
    if power_mode not in ('learned_both','fixed_hello_learn_data','fixed_both_learn_route','fixed_100mw'):
        raise ValueError('Unknown power mode (learned_both, fixed_hello_learn_data, fixed_both_learn_route, fixed_100mw)')
    if power_mode=='fixed_100mw' and updates_per_step:
        raise ValueError('Fixed-power reference is eval-only; cannot update critic with unfrozen power heads')
    learner_dev=resolve_torch_device_v395(learner_device,'learner_device')
    world_dev=resolve_torch_device_v395(world_device,'world_device')
    learner_device,world_device=str(learner_dev),str(world_dev)
    if world_dev.type=='cuda' and not wp.is_cuda_available():
        raise RuntimeError('CUDA World requires Warp CUDA and an NVIDIA driver')
    replay_dev=(resolve_torch_device_v395(replay_device,'replay_device')
        if replay_device is not None else
        (learner_dev if learner_dev==world_dev else torch.device('cpu')))
    if strict_host_checks is None:strict_host_checks=(world_dev.type=='cpu')
    if type(strict_host_checks) is not bool:
        raise ValueError('strict_host_checks must be bool or None')
    if updates_per_step>0 and batch_size>min(replay_capacity,envs*steps):
        raise ValueError('batch_size exceeds replay capacity or available transitions')
    torch.manual_seed(seed);np.random.seed(seed)
    rng=np.random.default_rng(seed)
    world=make_one_hop_world_v365(envs=envs,seed=seed,device=world_device,enabled=True,
                                 idle_power_w=idle_power_w,rx_power_w=rx_power_w,
                                 hello_frame_bytes=hello_frame_bytes,ack_power_w=ack_power_w,
                                 max_events_per_step=max_events_per_step,
                                 gcs_hello_power_w=gcs_hello_power_w,
                                 neighbor82_v377=neighbor82_v377,
                                 c3_gates_cognition_v401=(reward_information_mode_v393=='gcs_c3_strict_v401'),
                                 learned_ack_power_v392=(ack_power_mode=='learned'),
                                 accel_energy_optin_v393=accel_energy_optin_v393,
                                 dsdv_anti_farm_v394=dsdv_anti_farm_v394,
                                 dsdv_app_ack_priority_v388=dsdv_app_ack_priority_v388,coalesce_queued_app_ack_v388=coalesce_queued_app_ack_v388,
                                 zhang_once_per_cell_v387=(neighbor82_v377 or dsdv_anti_farm_v394))
    # V368 opt-in removes HELLO from trainable actor outputs and targets;
    # never simply clamp the simulated PHY while training a fictitious RF head.
    fixed_h=(float(max_learned_power_w) if power_mode=='fixed_both_learn_route'
        else (POWER_REF if fixed_hello_w_override is None else float(fixed_hello_w_override))
        if power_mode=='fixed_hello_learn_data' else None)
    fixed_d=float(max_learned_power_w) if power_mode=='fixed_both_learn_route' else None
    model=HybridMATD3V344(
        obs_dim=actor_obs_dim,device=learner_device,seed=seed,
        fixed_hello_power_w=fixed_h,fixed_data_power_w=fixed_d,
        max_learned_power_w=float(max_learned_power_w),
        learn_ack_power=(ack_power_mode=='learned'),
    )
    init_hello=POWER_REF if fixed_h is None else fixed_h
    init_data=POWER_REF if fixed_d is None else fixed_d
    prior_hello=torch.full((envs,6),init_hello,dtype=torch.float32,device=world_dev)
    prior_data=torch.full((envs,6),init_data,dtype=torch.float32,device=world_dev)
    prior_ack=(torch.full((envs,6),ack_power_w,dtype=torch.float32,device=world_dev)
               if ack_power_mode=='learned' else None)
    replay=JointTensorReplayV383(replay_capacity,actor_obs_dim,continuous_dim=model.cont_dim,device=str(replay_dev));last={}
    counters=_counters(world)
    peer_counter=world.network.data['stats_peer'].numpy().astype(np.int64).copy()
    previous={key:world.network.data[key].numpy().astype(np.int64).copy()
              for key in ('gcs_max_gain_v364','peer_max_gain_v364',
                          'source_direct_ack_phy_ok','source_direct_ack_phy_fail',
                          'stats_e2e','stats_retransmit_started_v393')}
    sum_fields={'gcs_packets':0,'gcs_offered_cutoff':0,'gcs_admitted_cutoff':0,'gcs_requested_cutoff':0,'peer_packets':0,'hello_packets':0,
                'hello_tx_airtime_us':0,'data_tx_airtime_us':0,
                'ack_tx_airtime_us':0,'uav_total_tx_airtime_us':0,
                'ack_phy_ok':0,'ack_phy_fail':0,'app_e2e_acks_accepted':0,
                'gcs_max_count_gain':0,'peer_max_count_gain':0,
                'radio_energy_j':0.,'radio_idle_baseline_exempt_j':0.,'reward_total':0.,'mission_reward_total':0.,
                'v393_oracle_information_reward_total':0.,'v393_adjusted_mission_total':0.,
                'energy_hello_tx_j':0.,'energy_data_tx_j':0.,
                'energy_ack_tx_j':0.,
                'energy_rx_idle_j':0.,
                'energy_flight_j':0.,'energy_total_battery_drain_j':0.,
                'energy_retired_reserve_j':0.,'energy_total_consumed_j':0.,
                'energy_battery_rounding_j':0.,
                'total_uav_distance_m':0.,'active_uav_seconds':0.,
                'mac_retries':0,'mac_actual_retransmit_starts_v393':0,'replay_transitions_generated':0,
                'candidate_peer_decisions':0,'candidate_gcs_decisions':0,
                'candidate_silent_decisions':0,'allowed_active_peer_decisions':0,'power_active_samples':0,'gcs_info_gain_v387':0.,'neighbor82_completed_gcs_v387':{}}
    power_hello_sum=power_data_sum=0.
    max_hello_setting=max_data_setting=None
    power_ack_sum=0.
    max_ack_setting=None
    min_ack_setting=None
    bad_overflow=0
    contract=training_contract(world,dict(batch_size=batch_size,
        learning_starts=legacy_ls,learning_starts_transitions=transition_ls,
        updates_per_step=updates_per_step,epsilon=epsilon,power_mode=power_mode,
        actor_obs_dim=actor_obs_dim,peer_observation_mode=observed_mode,
        fixed_hello_power_w=fixed_h,fixed_data_power_w=fixed_d,
        max_learned_power_w=max_learned_power_w,learner_device=learner_device,
        world_device=world_device,replay_device=str(replay_dev),
        motion_ablation_env=motion_ablation_snapshot_for_contract_v395(world),
        **({'ack_power_mode':ack_power_mode,'replay_continuous_dim':model.cont_dim}
           if ack_power_mode=='learned' else {}),
        **({'reward_information_mode_v393':reward_information_mode_v393}
           if reward_information_mode_v393!='zhang_oracle_v392' else {}),
        **({'accel_energy_optin_v393':True} if accel_energy_optin_v393 else {}),
        **({'dsdv_anti_farm_v394':True} if dsdv_anti_farm_v394 else {}),
        **({'reward_local_weight_v394':reward_local_coefficient_v394,
            'reward_gcs_weight_v394':reward_gcs_coefficient_v394}
           if reward_information_mode_v393=='weighted_gcs_v394' else {}),
        replay_capacity=replay_capacity,prune_fixed_power_obs_v376=prune_fixed_power_obs_v376))
    episode_state=new_episode_state(envs)
    start_step=0
    if resume_path is not None:
        # Materialize the same lazy observation scratch arrays as a running world.
        hop_observation95_v365(world,prior_hello,prior_data,max_power_w=max_learned_power_w,
                                learner_device=learner_device,prior_ack=prior_ack)
        saved=restore_one_hop_checkpoint(resume_path,world,model,replay,contract)
        start_step=saved['next_step']
        prior_hello=saved['prior_hello'].to(device=world_dev,dtype=torch.float32)
        prior_data=saved['prior_data'].to(device=world_dev,dtype=torch.float32)
        if ack_power_mode=='learned':prior_ack=saved['prior_ack'].to(device=world_dev,dtype=torch.float32)
        counters,peer_counter,previous=saved['counters'],saved['peer_counter'],saved['previous']
        sum_fields=saved['sum_fields'];last=saved['last']
        episode_state=saved['episode_state']
        power_hello_sum,power_data_sum=saved['power_hello_sum'],saved['power_data_sum']
        max_hello_setting,max_data_setting=saved['max_hello_setting'],saved['max_data_setting']
        if ack_power_mode=='learned':
            power_ack_sum=saved['power_ack_sum']
            max_ack_setting=saved['max_ack_setting']
            min_ack_setting=saved['min_ack_setting']
        bad_overflow=saved['bad_overflow'];rng.bit_generator.state=saved['rng_state']
    end_step=min(steps,stop_after_steps) if stop_after_steps is not None else steps
    if start_step>=end_step:raise ValueError('Resume must request steps beyond the saved checkpoint')
    for t in range(start_step,end_step):
        battery_pre=(world.buffers['battery'].numpy().astype(np.float64).copy() if world_dev.type=='cpu'
                     else wp.to_torch(world.buffers['battery']).clone())
        battery_comp_pre=(world.buffers['battery_comp'].numpy().copy() if world_dev.type=='cpu'
                          else wp.to_torch(world.buffers['battery_comp']).clone())
        pos_pre=(world.buffers['positions'].numpy()[:,:,:2].astype(np.float64).copy() if world_dev.type=='cpu'
                 else wp.to_torch(world.buffers['positions'])[:,:,:2].clone())
        obs=hop_observation95_v365(world,prior_hello,prior_data,max_power_w=max_learned_power_w,
                                    learner_device=learner_device,prior_ack=prior_ack)
        if observed_mode=='unknown':
            obs=mask_actor_peer_telemetry_v369(obs)
        if actor_obs_mode=='compact90':
            obs=compact_peer_distance_v370(obs)
        elif actor_obs_mode=='nopeer60':
            obs=compact_no_peer_v370(obs)
        if prune_fixed_power_obs_v376:
            obs=prune_fixed_radio_obs_v376(obs,power_mode)
        if obs.shape!=(envs,6,actor_obs_dim):
            raise RuntimeError(f'V376 Actor observation shape wrong: {obs.shape} != {(envs,6,actor_obs_dim)}')
        in_warmup = is_warmup_v380(
            vector_step=t, transitions_before=sum_fields['replay_transitions_generated'],
            legacy_steps=legacy_ls, transitions_threshold=transition_ls)
        action=model.act(obs,epsilon=1. if in_warmup else epsilon)
        act=action['continuous'].detach().clone()
        if in_warmup:
            # Legacy .5W path retains RNG and exact prior exploration.
            # V371 capped path samples learned heads first, then passes
            # through SAME differentiable execution mapping as actor/target.
            if float(max_learned_power_w)<P_MAX:
                policy_random=torch.rand(
                    (*act.shape[:2],model.actor_policy_cont_dim),device=act.device,
                    dtype=act.dtype)*2-1
                act=model._policy_to_executed_cont(policy_random)
            else:
                act=model._project_executed_xy(torch.rand_like(act)*2-1)
            act*=(obs[...,9:10].to(act.device)>.5)
            if fixed_h is not None:
                # Actual fixed radio heads cannot be changed by exploratory
                # action noise, including the legacy cap=0.5 case.
                ref=2.*(fixed_h-P_MIN)/(P_MAX-P_MIN)-1.
                act[...,2]=torch.where(obs[...,9].to(act.device)>.5,
                    torch.full_like(act[...,2],ref),0.)
            if fixed_d is not None:
                data_ref=2.*(fixed_d-P_MIN)/(P_MAX-P_MIN)-1.
                act[...,3]=torch.where(obs[...,9].to(act.device)>.5,
                    torch.full_like(act[...,3],data_ref),0.)
        if power_mode=='fixed_100mw':
            # No gradients/optimizer updates allowed in this evaluation mode.
            normalized=2.*(POWER_REF-P_MIN)/(P_MAX-P_MIN)-1.
            act[...,2:]=normalized
        act=model._mask_inactive_cont(act,obs[...,9].to(act.device)>.5)
        chosen=action['destination'].detach().to(device=world_dev,dtype=torch.int32).contiguous()
        allowed=hop_mask_v365(world,learner_device=world_device)
        if not bool(allowed.gather(-1,chosen.long().unsqueeze(-1)).all()):
            raise RuntimeError('Actor selected unknown/non-one-hop neighbor')
        sum_fields['candidate_peer_decisions']+=int(((chosen>=1)&(chosen<=6)).sum())
        sum_fields['candidate_gcs_decisions']+=int((chosen==7).sum())
        sum_fields['candidate_silent_decisions']+=int((chosen==0).sum())
        sum_fields['allowed_active_peer_decisions']+=int(allowed[...,1:7].sum())
        executed=act.detach().to(device=world_dev,dtype=torch.float32).contiguous()
        h=(torch.full((envs,6),fixed_h,dtype=torch.float32,device=world_dev)
           if fixed_h is not None else normalized_power_w_v365(executed[...,2],strict=strict_host_checks))
        d=(torch.full((envs,6),fixed_d,dtype=torch.float32,device=world_dev)
           if fixed_d is not None else normalized_power_w_v365(executed[...,3],strict=strict_host_checks))
        active=obs[...,9].detach().to(device=world_dev)>.5
        # Inactive radio settings use normalized -1 (P_MIN), for every cap/mode.
        h=torch.where(active,h,torch.full_like(h,P_MIN))
        d=torch.where(active,d,torch.full_like(d,P_MIN))
        if bool((h>max(float(fixed_h or P_MIN),max_learned_power_w)+1e-6).any()) or bool((d>max_learned_power_w+1e-6).any()):
            raise RuntimeError('RF cap violated by actual radio commands')
        if ack_power_mode=='learned':
            a=normalized_power_w_v365(executed[...,4],strict=strict_host_checks)
            a=torch.where(active,a,torch.full_like(a,P_MIN))
            if bool((a>max_learned_power_w+1e-6).any()):
                raise RuntimeError('Learned ACK RF cap exceeded')
        else:
            a=None
        world.step_radio_power(wp.from_torch(executed[...,:2].contiguous()),
                               wp.from_torch(chosen),h,d,ack_power_w=a)
        # V372 measured battery accounting: propulsion is residual after
        # physically charged frame TX (with PA corrections) and RX/IDLE.
        # Snapshot before optional episode auto-reset.
        n=world.network.data
        if bool((n['overflow'].numpy()!=0).any()) or bool((world.buffers['step_blocked'].numpy()!=0).any()):
            raise RuntimeError(f'V373 invalid MAC event transition at step {t}: '
                               f'overflow={n["overflow"].numpy().tolist()}; '
                               f'event budget={world.params.max_events}. '
                               'No energy/replay metrics may be claimed for a failed world.')
        ledger=decompose_step_energy_v386(world,battery_pre,ack_power_w,battery_comp_pre=battery_comp_pre)
        active=post_preflight_active_v388(world,active)
        sh,sd,na,mh,md=powered_sample_v387(h,d,active)
        power_hello_sum+=sh;power_data_sum+=sd
        sum_fields['power_active_samples']+=na
        if na:
            max_hello_setting=mh if max_hello_setting is None else max(max_hello_setting,mh)
            max_data_setting=md if max_data_setting is None else max(max_data_setting,md)
        if ack_power_mode=='learned' and na:
            aa=a[active]
            power_ack_sum+=float(aa.sum())
            amax,amin=float(aa.max()),float(aa.min())
            max_ack_setting=amax if max_ack_setting is None else max(max_ack_setting,amax)
            min_ack_setting=amin if min_ack_setting is None else min(min_ack_setting,amin)
        hello_j,data_j,ack_j,listen_j,propulsion_j=(
            ledger['hello_j'],ledger['data_j'],ledger['ack_j'],
            ledger['listen_j'],ledger['flight_physical_j'])
        drain,retired_j=ledger['drain_j'],ledger['retired_j']
        ack_us,hu,du,us=(ledger['ack_us'],ledger['hu'],ledger['du'],ledger['us'])
        # V380 D1-C16 lexical Python 3.11 diagnostic remains useful after
        # the V386 funded-energy refactor: reject future nonfinite/negative
        # flight ledgers and include all MAC/mission-state diagnostics.
        if not np.isfinite(propulsion_j) or propulsion_j < -1e-3:
            raise RuntimeError(f'V373 negative energy: propulsion={propulsion_j}; over={n["overflow"].numpy().tolist()}; blocked={world.buffers["step_blocked"].numpy().tolist()}; failed={world.buffers["failed"].numpy().tolist()}; done={world.buffers["done"].numpy().tolist()}')
        accumulate_energy_stats_v388(world,sum_fields,battery_pre,pos_pre,ledger,active)
        next_obs=hop_observation95_v365(world,h,d,max_power_w=max_learned_power_w,
            learner_device=learner_device,prior_ack=(a if ack_power_mode=='learned' else None)).detach().clone()
        if observed_mode=='unknown':
            next_obs=mask_actor_peer_telemetry_v369(next_obs)
        if actor_obs_mode=='compact90':
            next_obs=compact_peer_distance_v370(next_obs)
        elif actor_obs_mode=='nopeer60':
            next_obs=compact_no_peer_v370(next_obs)
        if prune_fixed_power_obs_v376:
            next_obs=prune_fixed_radio_obs_v376(next_obs,power_mode)
        if next_obs.shape!=(envs,6,actor_obs_dim):
            raise RuntimeError('V376 next/replay Actor observation ABI mismatch')
        diff,counters=_fresh_stats(world,counters)
        peer_now=world.network.data['stats_peer'].numpy().astype(np.int64)
        delta_peer=peer_now-peer_counter
        if bool((delta_peer<0).any()):raise RuntimeError('Nonmonotone peer packet count')
        peer_counter=peer_now.copy()
        cur={key:world.network.data[key].numpy().astype(np.int64)
             for key in previous}
        delta={key:cur[key]-previous[key] for key in previous}
        if any(bool((v<0).any()) for v in delta.values()):
            raise RuntimeError('Nonmonotone MAX information counters')
        previous={key:arr.copy() for key,arr in cur.items()}
        sum_fields['ack_phy_ok']+=int(delta['source_direct_ack_phy_ok'].sum())
        sum_fields['ack_phy_fail']+=int(delta['source_direct_ack_phy_fail'].sum())
        sum_fields['app_e2e_acks_accepted']+=int(delta['stats_e2e'].sum())
        mission=wp.to_torch(world.buffers['reward']).float().clone()
        # Reward measures funded radio energy, never requested PA joules.
        joules=ledger['radio_per_uav'].sum(dim=-1).to(device=world_dev,dtype=torch.float32)
        tries=torch.as_tensor(diff['stats_retry'],device=world_dev,dtype=torch.float32)
        idle_baseline=funded_idle_baseline_v386(world,active,idle_power_w)
        sum_fields['radio_idle_baseline_exempt_j']+=float(idle_baseline.sum())
        # Neighbor82 uses bounded GCS received DS information, not infinite
        # raw-count hover/gossip credits. Retain old diagnostics for metrics.
        novel=(torch.zeros_like(mission) if reward_information_mode_v393=='gcs_c3_strict_v401'
               else gcs_information_gain_v387(world,
                   freeze_confirmed_targets_v401=bool(world.params.zhang_once_per_cell_v387))
               if world.params.network_information_gain_reward_v387
               else torch.as_tensor(delta['gcs_max_gain_v364'],device=world_dev,dtype=torch.float32))
        peer_novel=(torch.zeros_like(novel) if world.params.network_information_gain_reward_v387
                    else torch.as_tensor(delta['peer_max_gain_v364'],device=world_dev,dtype=torch.float32))
        if world.params.network_information_gain_reward_v387:
            sum_fields['gcs_info_gain_v387']+=float(novel.sum())
        oracle_cog=wp.to_torch(world.buffers['v288_cognitive_bonus']).float().clone()
        oracle_disc=wp.to_torch(world.buffers['v288_discovery_bonus']).float().clone()
        oracle_information=oracle_cog+oracle_disc
        local_weight=reward_local_coefficient_v394
        reward=compose_information_reward_v393(
            mission=mission,oracle_cognitive=oracle_cog,oracle_discovery=oracle_disc,
            gcs_information_gain=novel,peer_information_gain=peer_novel,
            radio_energy_j=joules,mac_retry_timeouts=tries,
            failed=wp.to_torch(world.buffers['failed']),
            radio_idle_baseline_j=idle_baseline,mode=reward_information_mode_v393,
            local_weight_v394=reward_local_weight_v394,
            gcs_weight_v394=reward_gcs_weight_v394,
            discovery_is_gcs_verified=bool(world.params.enforce_xue_blackout_c3_v395 and world.params.neighbor82_v377),
            cognition_is_gcs_verified=bool(world.params.c3_gates_cognition_v401))
        sum_fields['v393_oracle_information_reward_total']+=float(oracle_information.sum())
        local_info=(0.0 if world.params.c3_gates_cognition_v401 else (oracle_cog if (world.params.enforce_xue_blackout_c3_v395 and world.params.neighbor82_v377) else oracle_information))
        sum_fields['v393_adjusted_mission_total']+=float((mission-(1.-local_weight)*local_info).sum())
        terminated=wp.to_torch(world.buffers['terminated']).float().clone()
        done=wp.to_torch(world.buffers['done']).bool().clone()
        replay.add_batch({'observation':obs.detach(),'next_observation':next_obs,
            'continuous':executed,'one_hot':action['one_hot'].detach(),
            'reward':reward.detach(),'terminated':terminated.detach()})
        sum_fields['replay_transitions_generated']+=envs
        ready_for_update = may_update_v380(
            vector_step=t, transitions_after=sum_fields['replay_transitions_generated'],
            legacy_steps=legacy_ls, transitions_threshold=transition_ls)
        if power_mode in ('learned_both','fixed_hello_learn_data','fixed_both_learn_route') and ready_for_update and len(replay)>=batch_size:
            for _ in range(updates_per_step):
                last=model.update(replay.sample(batch_size,rng))
        sum_fields['gcs_packets']+=int(diff['pdr_gcs_received'].sum())
        sum_fields['gcs_offered_cutoff']+=int(diff['pdr_gcs_offered'].sum())
        sum_fields['gcs_admitted_cutoff']+=int(diff['pdr_gcs_admitted'].sum())
        sum_fields['gcs_requested_cutoff']+=int(diff['pdr_gcs_requested'].sum())
        sum_fields['peer_packets']+=int(delta_peer.sum())
        sum_fields['hello_packets']+=int(diff['stats_control_generated_v312'].sum())
        n=world.network.data
        # Actual per-UAV on-air microseconds, not requested/queued frames.
        # Separate DATA, HELLO, and ACK/other PHY; exclude grid index 6 GCS.
        sum_fields['hello_tx_airtime_us']+=int(n['hello_tx_airtime_us'].numpy()[:,:6].sum())
        sum_fields['data_tx_airtime_us']+=int(n['data_tx_airtime_us'].numpy()[:,:6].sum())
        sum_fields['uav_total_tx_airtime_us']+=int(n['tx_airtime'].numpy()[:,:6].sum())
        sum_fields['ack_tx_airtime_us']+=int(ledger['ack_us_sum'])
        if sum_fields['hello_tx_airtime_us']+sum_fields['data_tx_airtime_us']>sum_fields['uav_total_tx_airtime_us']+10:
            raise RuntimeError('HELLO+DATA airtime exceeds actual total TX airtime')
        sum_fields['gcs_max_count_gain']+=int(delta['gcs_max_gain_v364'].sum())
        sum_fields['peer_max_count_gain']+=int(delta['peer_max_gain_v364'].sum())
        sum_fields['mac_retries']+=int(diff['stats_retry'].sum())  # legacy ACK timeouts (includes terminal drop)
        sum_fields['mac_actual_retransmit_starts_v393']+=int(delta['stats_retransmit_started_v393'].sum())
        sum_fields['radio_energy_j']+=float(joules.sum())
        sum_fields['reward_total']+=float(reward.sum())
        sum_fields['mission_reward_total']+=float(mission.sum())
        bad_overflow+=int(np.count_nonzero(world.network.data['overflow'].numpy()))
        if bad_overflow:raise RuntimeError('MAC overflow, invalid pilot')
        capture_completed_episodes(world,reward,episode_state)
        if neighbor82_v377 and t+1==end_step:
            from scripts.gpu.one_hop_metrics_v387 import neighbor82_snapshot_before_reset_v388
            last_neighbor_snapshot=neighbor82_snapshot_before_reset_v388(world.network, done)
        if bool(done.any()):
            if neighbor82_v377:
                sum_fields['neighbor82_completed_gcs_v387']=accumulate_neighbor82_completed_v387(
                    world.network,done,sum_fields['neighbor82_completed_gcs_v387'])
            world.auto_reset_gpu()
            counters=_counters(world)
            peer_counter=world.network.data['stats_peer'].numpy().astype(np.int64).copy()
            previous={key:world.network.data[key].numpy().astype(np.int64).copy()
                      for key in previous}
        prior_hello=torch.where(done[:,None],torch.full_like(h,init_hello),h).detach()
        prior_data=torch.where(done[:,None],torch.full_like(d,init_data),d).detach()
        if ack_power_mode=='learned':
            prior_ack=torch.where(done[:,None],torch.full_like(a,ack_power_w),a).detach()
        if checkpoint_path is not None and (t+1==end_step or (checkpoint_interval and (t+1)%checkpoint_interval==0)):
            save_one_hop_checkpoint(checkpoint_path,world,model,replay,contract,dict(
                next_step=t+1,prior_hello=prior_hello,prior_data=prior_data,
                **({'prior_ack':prior_ack} if ack_power_mode=='learned' else {}),
                counters=counters,peer_counter=peer_counter,previous=previous,
                sum_fields=sum_fields,last=last,episode_state=episode_state,power_hello_sum=power_hello_sum,
                power_data_sum=power_data_sum,max_hello_setting=max_hello_setting,
                max_data_setting=max_data_setting,bad_overflow=bad_overflow,rng_state=rng.bit_generator.state,
                **({'power_ack_sum':power_ack_sum,'max_ack_setting':max_ack_setting,
                    'min_ack_setting':min_ack_setting} if ack_power_mode=='learned' else {})))
    return build_final_one_hop_metrics_v392(world, locals())
from scripts.gpu.one_hop_cli_v383 import load_pilot_config_v365, main as _cli_main_v383
def main():
    return _cli_main_v383(run_one_hop_cpu_v365)
if __name__=='__main__':main()
