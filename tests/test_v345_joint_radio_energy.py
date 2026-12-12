"""End-to-end hybrid MATD3 power/recipient with RX+IDLE radio budget."""
import numpy as np
import pytest
import torch
from scripts.gpu.train_joint_radio_v345 import run_joint_radio_cpu_v345


def test_joint_matd3_cpu_uses_actual_tx_rx_idle_energy_in_reward():
    record=run_joint_radio_cpu_v345(envs=4,steps=10,seed=44,
        batch_size=8,learning_starts=2,updates_per_step=1,
        radio_idle_power_w=.2,radio_rx_power_w=.25)
    assert record['action_schema']=='xy2+p_hello1+p_data1+dest8'
    assert record['actor_obs_dim']==95
    assert record['critic_state_dim']==570
    assert record['critic_joint_action_dim']==72
    assert record['training_updates']>=2
    assert record['actual_hello_packets']>0
    assert record['total_uav_rx_idle_energy_j']>0
    assert record['total_uav_radio_energy_j']>record['total_uav_rx_idle_energy_j']
    assert record['gcs_delivered']+record['peer_delivered']>0
    assert record['app_action_counts']['non_silent']>0
    assert record['losses_finite']
    assert record['mac_overflow_worlds']==0
    assert record['radio_rx_idle_energy_accounted']
    assert not record['cuda_parity_tested']


def test_joint_radio_energy_rejects_invalid_hardware_rx_idle_profile():
    with pytest.raises(ValueError,match='radio'):
        run_joint_radio_cpu_v345(envs=1,steps=2,radio_idle_power_w=.2,radio_rx_power_w=.1)
