"""V338: real sensed DS DATA shares the same MAC as learned-power DSDV HELLO."""
import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.hello_data_experiment_v338 import run_traffic_rollout, make_world_params
from scripts.gpu.hello_power_world_v337 import HelloPowerWorldV337
from scripts.gpu.train_hello_power_v337 import movement_v337


def test_traffic_real_data_e2e_and_hello_coexist():
    params=make_world_params(envs=2,steps=8,seed=44)
    record=run_traffic_rollout(params, .1, steps=8, motion_mode='patrol', data_mode='gcs')
    assert record['gcs_offered']>0
    assert record['gcs_delivered']>0
    assert record['gcs_delivered']<=record['gcs_offered']
    assert record['hello_generated']>0
    assert record['data_and_ack_tx_energy_j']>0
    assert record['hello_tx_energy_j']>0
    assert record['mac_retries']>=0
    assert record['network_ack_count']>0
    assert not record['overflow_worlds']
    assert record['pdr_percent_at_cutoff']<=100
    assert record['rx_idle_energy_accounted'] is False


def test_silent_application_never_generates_data_but_hello_still_transmits():
    params=make_world_params(envs=2,steps=5,seed=44)
    record=run_traffic_rollout(params,.1,steps=5,motion_mode='stationary',data_mode='silent')
    assert record['gcs_offered']==record['gcs_delivered']==0
    assert record['hello_tx_energy_j']>0
    assert record['data_and_ack_tx_energy_j']==pytest.approx(0.,abs=1e-9)


def test_hello_500mw_keeps_data_phy_power_at_100mw_in_same_world():
    params=make_world_params(envs=1,steps=4,seed=44)
    world=HelloPowerWorldV337(params)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.ones((1,6),dtype=wp.int32,device='cpu')
    power=torch.full((1,6),.5)
    for _ in range(3):
        world.step_hello_power(movement_v337(world,'patrol',xy),dest,power)
    assert int(world.network.data['stats_gcs'].numpy().sum())>0
    # DATA/ACK is still 100mW even though HELLO is sent at 500mW.
    # The per-frame proof remains in V337 tx_packet_power_audit tests.
    assert int(world.network.dims.hello_power_control)==1
    assert float(world.params.tx_power_w)==pytest.approx(.1)
    assert np.any(world.network.data['hello_extra_energy_j'].numpy()[:,:6]>0)


def test_power_range_guard_and_true_cutoff_metric_definition():
    params=make_world_params(envs=2,steps=5,seed=44)
    with pytest.raises(ValueError,match='steps'):
        run_traffic_rollout(params,.1,steps=0)
    with pytest.raises(ValueError,match='controller'):
        run_traffic_rollout(params,.6,steps=5)
