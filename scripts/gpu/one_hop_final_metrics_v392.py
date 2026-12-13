"""V392 read-only summary builder: split long trainer without changing any metrics.

Only consumes explicit local variables at the end of a training rollout; intentionally
never reads unexposed World information or creates rewards. Contract/runtime remains
owned by train_one_hop_power_v365.py. No code-path change to frozen V336 baseline.
"""
from __future__ import annotations
import numpy as np
from scripts.gpu.one_hop_metrics_v387 import mean_active_power_v387
from scripts.gpu.one_hop_episode_metrics_v383 import episode_summary
from scripts.gpu.effective_runtime_manifest_v378 import make_effective_manifest_v378
from scripts.gpu.one_hop_action_units_v383 import P_MIN, P_MAX, POWER_REF


def build_final_one_hop_metrics_v392(world, values:dict)->dict:
    learner_device=values['learner_device']
    neighbor82_v377=values['neighbor82_v377']
    episode_state=values['episode_state']
    envs=values['envs']
    end_step=values['end_step']
    steps=values['steps']
    start_step=values['start_step']
    seed=values['seed']
    batch_size=values['batch_size']
    updates_per_step=values['updates_per_step']
    model=values['model']
    power_mode=values['power_mode']
    reward_information_mode_v393=values['reward_information_mode_v393']
    reward_local_coefficient_v394=values['reward_local_coefficient_v394']
    reward_gcs_coefficient_v394=values['reward_gcs_coefficient_v394']
    accel_energy_optin_v393=values['accel_energy_optin_v393']
    dsdv_anti_farm_v394=values['dsdv_anti_farm_v394']
    ack_power_mode=values['ack_power_mode']
    fixed_h=values['fixed_h']
    fixed_d=values['fixed_d']
    hello_frame_bytes=values['hello_frame_bytes']
    observed_mode=values['observed_mode']
    actor_obs_mode=values['actor_obs_mode']
    actor_obs_dim=values['actor_obs_dim']
    actor_obs_base_dim=values['actor_obs_base_dim']
    prune_fixed_power_obs_v376=values['prune_fixed_power_obs_v376']
    max_learned_power_w=values['max_learned_power_w']
    ack_power_w=values['ack_power_w']
    min_ack_setting=values['min_ack_setting']
    max_ack_setting=values['max_ack_setting']
    power_ack_sum=values['power_ack_sum']
    sum_fields=values['sum_fields']
    gcs_hello_power_w=values['gcs_hello_power_w']
    max_hello_setting=values['max_hello_setting']
    max_data_setting=values['max_data_setting']
    power_hello_sum=values['power_hello_sum']
    power_data_sum=values['power_data_sum']
    bad_overflow=values['bad_overflow']
    last=values['last']
    replay=values['replay']
    last_neighbor_snapshot=values.get('last_neighbor_snapshot', {})
    legacy_ls=values['legacy_ls']
    transition_ls=values['transition_ls']
    epsilon=values['epsilon']
    idle_power_w=values['idle_power_w']
    rx_power_w=values['rx_power_w']
    dsdv_app_ack_priority_v388=values['dsdv_app_ack_priority_v388']
    coalesce_queued_app_ack_v388=values['coalesce_queued_app_ack_v388']
    fixed_hello_w_override=values['fixed_hello_w_override']
    max_events_per_step=values['max_events_per_step']
    world_device=str(world.device)
    result={'profile':('V365_OPTIONAL_HOP_BY_HOP_APP_DS_LEARNED_TWO_POWERS_CPU'
                       if world_device=='cpu' and learner_device=='cpu' else
                       'V367_V365_CPU_WORLD_CUDA_MATD3_LEARNER_PILOT'
                       if world_device=='cpu' else
                       'V395_CUDA_WORLD_PARALLEL_RUNTIME_UNVERIFIED'),
            'world_device':world_device,'learner_device':learner_device,
            'enabled_only_when_explicitly_invoked':True,
            'baseline_v364_source_unmodified':True,
            'semantics':(
                'Actor chooses current receiver (one hop); successful Neighbor82 HELLO '
                'discovers only the direct sender (NO DSDV distance-vector); '
                'the peer merges source-provenanced DS and chooses a subsequent hop '
                'only on a later Actor step; MAC hop ACK remains enabled'
                if neighbor82_v377 else
                'Actor chooses current receiver (one hop), receiver merges provenance; '
                'a later local Actor action may send onward; DSDV remains control '
                'plane for direct links/ACK, no implicit app-level GCS forwarding'),
            'completed_episode_metrics':episode_summary(episode_state),
            'worlds':envs,'steps':end_step,'requested_steps':steps,
            'resume_start_step':start_step,'steps_this_invocation':end_step-start_step,'seed':seed,'batch_size':batch_size,
            'updates_per_step':updates_per_step,'training_updates':model.updates,
            'power_mode':power_mode,'ack_power_mode':ack_power_mode,
            'reward_information_mode_v393':reward_information_mode_v393,
            'reward_local_weight_v394':reward_local_coefficient_v394,
            'reward_gcs_weight_v394':reward_gcs_coefficient_v394,
            'accel_energy_optin_v393':accel_energy_optin_v393,
            'dsdv_anti_farm_v394':dsdv_anti_farm_v394,
            'replay_continuous_dim':model.cont_dim,'power_min_w':P_MIN,'power_max_w':max_learned_power_w,
            'reference_power_w':POWER_REF,
            'ack_power_learned':ack_power_mode=='learned',
            'hello_power_learned':power_mode=='learned_both',
            'data_power_learned':power_mode in ('learned_both','fixed_hello_learn_data'),
            'actor_continuous_learned_dim':(
                0 if power_mode=='fixed_100mw' else
                int(getattr(model,'actor_policy_cont_dim',model.cont_dim))),
            'fixed_hello_power_w':fixed_h,'fixed_data_power_w':fixed_d,
            'hello_always_periodic':True,
            'hello_frame_bytes':hello_frame_bytes,
            'hello_peer_telemetry_available':hello_frame_bytes in (82,110),
            'neighbor82_v377':neighbor82_v377,
            'hello_size_bytes_actual':hello_frame_bytes,
            'actor_peer_observation_mode':observed_mode,
            'actor_obs_mode':actor_obs_mode,'actor_obs_dim':actor_obs_dim,
            'actor_obs_base_dim':actor_obs_base_dim,
            'prune_fixed_power_obs_v376':prune_fixed_power_obs_v376,
            'pruned_obs_dim_count':actor_obs_base_dim-actor_obs_dim,
            'max_learned_power_w':float(max_learned_power_w),
            'effective_hello_data_power_ceiling_w':float(max_learned_power_w),
            'ack_power_w':float(ack_power_w),
            'min_p_ack_setting_w':(min_ack_setting if ack_power_mode=='learned' else float(ack_power_w) if sum_fields['power_active_samples'] else None),
            'max_p_ack_setting_w':(max_ack_setting if ack_power_mode=='learned' else float(ack_power_w) if sum_fields['power_active_samples'] else None),
            'mean_p_ack_setting_w':(mean_active_power_v387(power_ack_sum,sum_fields['power_active_samples'])
                                   if ack_power_mode=='learned' else float(ack_power_w)),
            'gcs_hello_power_w':float(gcs_hello_power_w),
            'max_events_per_step':world.params.max_events,
            'max_p_hello_setting_w':max_hello_setting,
            'max_p_data_setting_w':max_data_setting,
            'mean_p_hello_w':mean_active_power_v387(power_hello_sum,sum_fields['power_active_samples']),
            'mean_p_data_w':mean_active_power_v387(power_data_sum,sum_fields['power_active_samples']),
            'gcs_delivery_fraction_at_cutoff':(
                float(sum_fields['gcs_packets'])/sum_fields['gcs_offered_cutoff']
                if sum_fields['gcs_offered_cutoff'] else None),
            'gcs_pdr_is_matured':False,  # 10s TTL cohorts can remain in flight
            'gcs_information_bonus':reward_gcs_coefficient_v394*(sum_fields['gcs_info_gain_v387'] if world.params.network_information_gain_reward_v387 else sum_fields['gcs_max_count_gain']),
            'peer_information_bonus':0.0 if world.params.network_information_gain_reward_v387 else .2*sum_fields['peer_max_count_gain'],
            'mac_overflow_worlds':bad_overflow,'last_loss':last,
            'cuda_parity_tested':bool(values.get('cuda_parity_tested',False)),'full_training_completed':False,
            'current_replay_capacity':replay.capacity,
            'replay_size':len(replay),'replay_storage':f'{replay.device.type}_fp32_tensor_ring',
            'replay_allocated_bytes':replay.allocated_bytes,
            **sum_fields}
    # V372 report consumers used 'other TX' for ACK. Keep one read-only
    # output alias; never accumulate it into the physical energy total.
    result['energy_other_tx_j'] = result['energy_ack_tx_j']
    result['deprecated_metric_aliases'] = {'energy_other_tx_j': 'energy_ack_tx_j'}
    if neighbor82_v377:result.update(last_neighbor_snapshot)
    # V378: record the instantiated World, including opt-in overrides of
    # frozen V336 YAML. Metadata only; no change to physics/reward/learning.
    result['effective_config'] = make_effective_manifest_v378(
        world, run_settings={
            'envs': envs, 'steps': steps, 'seed': seed,
            'batch_size': batch_size, 'replay_capacity':replay.capacity, 'learning_starts': legacy_ls,
            'learning_starts_transitions': transition_ls,
            'learning_starts_unit': ('transitions' if transition_ls is not None else 'vector_steps_legacy'),
            'updates_per_step': updates_per_step, 'epsilon': epsilon,
            'power_mode': power_mode,
            'ack_power_mode':ack_power_mode,
            'reward_information_mode_v393':reward_information_mode_v393,
            'reward_local_weight_v394':reward_local_coefficient_v394,
            'reward_gcs_weight_v394':reward_gcs_coefficient_v394,
            'accel_energy_optin_v393':accel_energy_optin_v393,
            'dsdv_anti_farm_v394':dsdv_anti_farm_v394,
            'replay_continuous_dim':model.cont_dim,
            'idle_power_w': float(idle_power_w), 'rx_power_w': float(rx_power_w),
            'hello_frame_bytes': hello_frame_bytes,
            'neighbor82_v377': neighbor82_v377,
            'dsdv_app_ack_priority_v388': dsdv_app_ack_priority_v388,
            'coalesce_queued_app_ack_v388': coalesce_queued_app_ack_v388,
            'zhang_once_per_cell_v387':bool(world.params.zhang_once_per_cell_v387),
            'network_information_gain_reward_v387':bool(world.params.network_information_gain_reward_v387),
            'actor_obs_mode': actor_obs_mode,
            'peer_observation_mode': observed_mode,
            'prune_fixed_power_obs_v376': prune_fixed_power_obs_v376,
            'max_learned_power_w': float(max_learned_power_w),
            'fixed_hello_w_override': fixed_hello_w_override,
            'ack_power_w': float(ack_power_w),
            'gcs_hello_power_w': float(gcs_hello_power_w),
            'max_events_per_step_requested': max_events_per_step,
            'learner_device': learner_device,
            'world_device': world_device,
            'replay_device': str(replay.device),
        }, actor_obs_dim=actor_obs_dim)
    if any(not np.isfinite(x) for x in (result['reward_total'],result['radio_energy_j'],
        result['mean_p_hello_w'] or 0.,result['mean_p_data_w'] or 0.)):
        raise RuntimeError('Non-finite V365 measurements')
    return result
