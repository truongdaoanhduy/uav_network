"""G03 narrow CPU tests: direct DATA action 0..7 to correct real destination.

Relies on G02 received HELLO cache; does NOT change or re-audit G02 kernels.
"""
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.recipient_world_v341 import make_recipient_world_v341,recipient_mask_v341


def make_ready_world():
    world=make_recipient_world_v341(envs=1,seed=44)
    motion=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    silent=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    power=torch.full((1,6),.1)
    world.step_hello_power(motion,silent,power)
    return world,motion,power


def step_only_uav0(world,motion,power,recipient_code):
    action=np.zeros((1,6),dtype=np.int32)
    action[0,0]=recipient_code
    world.step_hello_power(motion,wp.array(action,dtype=wp.int32,device='cpu'),power)


@pytest.mark.parametrize('recipient_code,recipient_id',[(2,1),(4,3),(6,5)])
def test_absolute_recipient_id_data_reaches_only_selected_peer(recipient_code,recipient_id):
    world,motion,power=make_ready_world()
    mask=recipient_mask_v341(world).numpy()[0,0]
    assert bool(mask[recipient_code])
    for _ in range(3):step_only_uav0(world,motion,power,recipient_code)
    gen=world.network.data['ledger_gen'].numpy()[0,:,:,:]
    peers_with_uav0=[p for p in range(1,6) if np.any(gen[p,0,:]>=0)]
    assert peers_with_uav0==[recipient_id]
    assert int(world.network.data['stats_peer'].numpy()[0])>0
    assert int(world.network.data['stats_gcs'].numpy()[0])==0
    assert not bool(world.network.data['overflow'].numpy()[0])


def test_self_recipient_is_unselectable_and_emits_no_data():
    world,motion,power=make_ready_world()
    mask=recipient_mask_v341(world).numpy()[0,0]
    assert bool(mask[0])
    assert not bool(mask[1]) # code 1 = own UAV0
    for _ in range(2):step_only_uav0(world,motion,power,1)
    assert int(world.network.data['stats_peer'].numpy()[0])==0
    assert int(world.network.data['stats_gcs'].numpy()[0])==0
    assert not bool(world.network.data['overflow'].numpy()[0])


def test_missing_hello_rejects_just_selected_peer_before_injection():
    world,motion,power=make_ready_world()
    assert bool(recipient_mask_v341(world)[0,0,2])
    wp.to_torch(world.network.data['hello_rx_at_us'])[0,0,1]=-1
    assert not bool(recipient_mask_v341(world)[0,0,2])
    # The next step will transmit HELLO again, but the action must be
    # resolved against the cache that existed BEFORE any new HELLO reception.
    step_only_uav0(world,motion,power,2)
    assert int(world.network.data['stats_peer'].numpy()[0])==0
    assert not bool(world.network.data['overflow'].numpy()[0])


def test_gcs_action7_reaches_gcs_without_peer_delivery():
    world,motion,power=make_ready_world()
    assert bool(recipient_mask_v341(world)[0,0,7])
    for _ in range(2):step_only_uav0(world,motion,power,7)
    assert int(world.network.data['stats_gcs'].numpy()[0])>0
    assert int(world.network.data['stats_peer'].numpy()[0])==0
    assert not bool(world.network.data['overflow'].numpy()[0])


@pytest.mark.parametrize('broken_condition',['route_missing','route_expired','app_mask_off'])
def test_peer_recipient_refused_if_route_or_application_gate_disallows(broken_condition):
    world,motion,power=make_ready_world()
    assert bool(recipient_mask_v341(world)[0,0,2])
    if broken_condition=='route_missing':
        wp.to_torch(world.network.data['route_hop'])[0,0,1]=-1
    elif broken_condition=='route_expired':
        wp.to_torch(world.network.data['route_expiry'])[0,0,1]=int(world.network.data['now'].numpy()[0])
    else:
        wp.to_torch(world.buffers['mask'])[0,0,2]=0
    assert not bool(recipient_mask_v341(world)[0,0,2])
    step_only_uav0(world,motion,power,2)
    assert int(world.network.data['stats_peer'].numpy()[0])==0
    assert not bool(world.network.data['overflow'].numpy()[0])
