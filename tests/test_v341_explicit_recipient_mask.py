"""V341 real MAC explicit application recipient 0,SIX peers,GCS with HELLO mask."""

from dataclasses import replace
import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.recipient_world_v341 import make_recipient_world_v341, recipient_mask_v341


def test_eight_way_mask_contains_only_received_alive_routes_and_dirty():
    world=make_recipient_world_v341(envs=1,seed=44)
    mask=recipient_mask_v341(world)
    assert mask.shape==(1,6,8)
    assert bool((mask[...,0]==1).all())
    assert not bool(mask[...,1:].any())  # no DS evidence generated at init
    move=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    mute=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    world.step_hello_power(move,mute,torch.full((1,6),.1))
    mask=recipient_mask_v341(world)
    assert bool(mask[...,7].any())
    assert bool(mask[...,1:7].any())
    assert bool((mask[0,range(6),np.arange(6)+1]==0).all())
    assert not bool(world.network.data['overflow'].numpy().any())


def test_no_hello_rx_no_uav_app_target_even_if_route_exists():
    world=make_recipient_world_v341(envs=1,seed=44)
    move=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    world.step_hello_power(move,wp.zeros((1,6),dtype=wp.int32,device='cpu'),torch.full((1,6),.1))
    wp.to_torch(world.network.data['hello_rx_at_us'])[0,:6,:6]=-1
    m=recipient_mask_v341(world)
    assert bool((m[... ,1:7]==0).all())
    # Force-select peer 1 from UAV0 despite missing HELLO: must never inject.
    forced=np.zeros((1,6),dtype=np.int32);forced[0,0]=2
    offered_before=world.network.data['pdr_gcs_offered'].numpy().copy()
    peer_before=world.network.data['stats_peer'].numpy().copy()
    world.step_hello_power(move,wp.array(forced,dtype=wp.int32,device='cpu'),torch.full((1,6),.1))
    assert (world.network.data['stats_peer'].numpy()==peer_before).all()
    assert (world.network.data['pdr_gcs_offered'].numpy()==offered_before).all()


def test_explicit_gcs_code7_runs_real_data_through_mac():
    world=make_recipient_world_v341(envs=2,seed=44)
    move=wp.zeros((2,6,2),dtype=wp.float32,device='cpu')
    to_gcs=wp.full((2,6),7,dtype=wp.int32,device='cpu')
    for _ in range(5):world.step_hello_power(move,to_gcs,torch.full((2,6),.1))
    assert int(world.network.data['stats_gcs'].numpy().sum())>0
    assert int(world.network.data['stats_e2e'].numpy().sum())>0
    assert not world.network.data['overflow'].numpy().any()


def test_invalid_recipient_id8_rejected_on_device_before_network_tx():
    world=make_recipient_world_v341(envs=1,seed=44)
    move=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    invalid=wp.full((1,6),8,dtype=wp.int32,device='cpu')
    prev=world.network.data['now'].numpy().copy()
    world.step_hello_power(move,invalid,torch.full((1,6),.1))
    assert bool(world.buffers['failed'].numpy()[0])
    assert int(world.network.data['now'].numpy()[0])==int(prev[0])


def test_mutated_oracle_peer_position_cannot_unmask_recipient():
    world=make_recipient_world_v341(envs=1,seed=44)
    wp.to_torch(world.network.data['hello_rx_at_us'])[0,:6,:6]=-1
    before=recipient_mask_v341(world).clone()
    positions=wp.to_torch(world.buffers['positions'])
    positions[0,1,:2]=positions[0,0,:2]
    after=recipient_mask_v341(world)
    torch.testing.assert_close(before,after)


def test_gcs_only_old_compact1_equals_new_explicit7_byte_for_byte_cpu():
    from scripts.gpu.peer_ds_evidence_v340 import make_peer_world_v340
    old=make_peer_world_v340(envs=2,seed=44,data_mule=True)
    new=make_recipient_world_v341(envs=2,seed=44,enable_data_mule=True)
    xy=wp.zeros((2,6,2),dtype=wp.float32,device='cpu')
    p=torch.full((2,6),.1)
    compact=wp.ones((2,6),dtype=wp.int32,device='cpu')
    explicit=wp.full((2,6),7,dtype=wp.int32,device='cpu')
    for _ in range(4):
        old.step_hello_power(xy,compact,p)
        new.step_hello_power(xy,explicit,p)
    for field in ('stats_gcs','stats_peer','stats_e2e','stats_retry','ledger_gen',
                  'tx_airtime','pdr_gcs_offered','pdr_gcs_received','hello_rx_at_us'):
        np.testing.assert_array_equal(old.network.data[field].numpy(),new.network.data[field].numpy(),
                                      err_msg=f'V341 altered frozen compact3 behavior at {field}')
    for field in ('positions','battery','obs','reward'):
        np.testing.assert_array_equal(old.buffers[field].numpy(),new.buffers[field].numpy(),
                                      err_msg=f'V341 changed mission state at {field}')
