"""Mandatory fresh from-reset V345 full-flow CPU integration after EVERY gate lock.

Checks actual mission and DSDV/Warp network with policy, independent HELLO/DATA
power, packet injection/decode, local DS update, reward, battery, replay TD3,
subsequent observation and selective per-environment reset. Not a full 20K run.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
from scripts.gpu.train_joint_radio_v345 import _obs95, run_joint_radio_cpu_v345
from scripts.gpu.recipient_world_v341 import recipient_mask_v341
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344




@pytest.mark.parametrize('seed',(43,44))
def test_full_flow_actor_replay_critic_update_with_real_network(seed):
    # Starts with a new world and a fresh policy/optimizer on every invocation.
    rec=run_joint_radio_cpu_v345(envs=4,steps=10,seed=seed,batch_size=8,
        learning_starts=2,updates_per_step=1,epsilon=.3,
        radio_idle_power_w=.2,radio_rx_power_w=.25)
    assert rec['envs']==4 and rec['steps']==10 and rec['seed']==seed
    assert rec['action_schema']=='xy2+p_hello1+p_data1+dest8'
    assert rec['zhang_eq27_28_integrated']
    assert rec['profile'].startswith('V364_') and rec['ds_fusion_mode']=='zhang_max'
    assert rec['gcs_packet_reward_disabled_v362'] and rec['peer_packet_reward_disabled_v364']
    assert rec['gcs_max_count_increase']<=rec['gcs_accepted_entries']*65535*2
    assert rec['peer_max_count_increase']<=rec['peer_accepted_entries']*65535*2
    assert rec['gcs_information_reward_total']==2.*rec['gcs_max_count_increase']
    assert rec['peer_information_reward_total']==.2*rec['peer_max_count_increase']
    assert rec['zhang_cognitive_reward_total']>0
    assert np.isfinite(rec['zhang_discovery_reward_total'])
    assert rec['scenario_altitude_m']==100.0 and rec['scenario_fov_radius_m']==100.0
    assert rec['scenario_vmax_mps']==40.0 and rec['scenario_amax_mps2']==8.0
    assert rec['actor_obs_dim']==95
    assert rec['critic_state_dim']==570 and rec['critic_joint_action_dim']==72
    assert rec['training_updates']>=2
    assert rec['losses_finite']
    assert rec['last_loss']['critic_loss'] is not None
    assert np.isfinite(float(rec['last_loss']['critic_loss']))
    assert rec['actual_hello_packets']>0
    assert rec['gcs_delivered']+rec['peer_delivered']>0
    assert rec['app_action_counts']['non_silent']>0
    assert rec['total_uav_rx_idle_energy_j']>0
    assert rec['total_uav_radio_energy_j']>=rec['total_uav_rx_idle_energy_j']
    assert rec['mac_overflow_worlds']==0
    assert not rec['cuda_parity_tested']
