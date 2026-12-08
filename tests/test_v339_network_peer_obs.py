"""V339: actor's peer inputs may only come from successful HELLO110 decoding."""
import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.hello_telemetry_world_v339 import HelloTelemetryWorldV339
from scripts.gpu.network_peer_observation_v339 import network_actor85_from_world_v339
from scripts.gpu.hello_data_experiment_v338 import make_world_params
from dataclasses import replace


def make_world(envs=1,seed=44):
    params=replace(make_world_params(envs=envs,steps=6,seed=seed),obs_schema_v2=True)
    return HelloTelemetryWorldV339(params)


def test_hello110_peer_observation_from_successful_network_decode():
    world=make_world()
    before=network_actor85_from_world_v339(world)
    assert before.shape==(1,6,85)
    # Mission reset itself advances DSDV HELLO reception; no assumption of an empty cache.
    cached_before=world.network.data["hello_rx_at_us"].numpy()[:,:6,:6]
    np.testing.assert_equal(int(before[...,-38:-3].reshape(1,6,5,7)[...,4].sum().item()),
                            int(np.count_nonzero(cached_before>=0)))
    zeros=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.ones((1,6),dtype=wp.int32,device='cpu')
    world.step_hello_power(zeros,dest,torch.full((1,6),.1))
    obs=network_actor85_from_world_v339(world)
    peers=obs[...,-38:-3].reshape(1,6,5,7)
    decoded=world.network.data['hello_rx_at_us'].numpy()
    count=int(np.count_nonzero(decoded[:,:6,:6]>=0))
    assert count>0
    assert int(peers[...,4].sum().item())==count
    assert torch.isfinite(obs).all()
    assert world.network.dims.enable_peer_telemetry==1
    assert int(world.network.dims.hello_power_control)==1


def test_unreceived_peer_truth_mutation_cannot_update_anothers_actor():
    world=make_world()
    zeros=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    world.step_hello_power(zeros,dest,torch.full((1,6),.1))
    before=network_actor85_from_world_v339(world).clone()
    positions=wp.to_torch(world.buffers['positions'])
    # Alter peer 1 simulator truth, but deliver NO new packet; UAV 0 must see
    # only cached decoded HELLO (do not change its own pose).
    positions[0,1,0]+=300.
    positions[0,1,1]+=300.
    world._observe()
    after=network_actor85_from_world_v339(world)
    torch.testing.assert_close(after[0,0],before[0,0])


def test_hello_peer_ttl_expiry_invalidates_actor_slot():
    world=make_world()
    zeros=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    world.step_hello_power(zeros,wp.zeros((1,6),dtype=wp.int32,device='cpu'),torch.full((1,6),.1))
    prior=network_actor85_from_world_v339(world)
    assert (prior[0,0,-38:-3].reshape(5,7)[:,4]>0).any()
    wp.to_torch(world.network.data['now'])[0]+=3_000_000
    world._observe()
    after=network_actor85_from_world_v339(world)
    peer=after[0,0,-38:-3].reshape(5,7)
    assert bool((peer[:,4]==0).all())
    assert bool((peer[:,5]==1).all())
    assert bool((peer[:,6]==1).all())


def test_v339_does_not_fall_back_to_hello90_or_truth_fo_v():
    params=make_world_params(envs=1,steps=2,seed=44)
    with pytest.raises(ValueError,match='HELLO110'):
        HelloTelemetryWorldV339(params)


def test_close_peer_without_decoded_hello_is_not_visible():
    world=make_world()
    positions=wp.to_torch(world.buffers['positions'])
    # Place UAV1 at the same physical point as UAV0, then invalidate *all*
    # receiver-local HELLOs. This must not become an oracle peer detection.
    positions[0,1,:2]=positions[0,0,:2]
    wp.to_torch(world.network.data['hello_rx_at_us'])[0,:6,:6]=-1
    world._observe()
    obs=network_actor85_from_world_v339(world)
    peers=obs[...,-38:-3].reshape(1,6,5,7)
    assert bool((peers[...,4]==0).all())
    assert bool((peers[...,5]==1).all())
    assert bool((peers[...,6]==1).all())
    # Physical collision remains the simulator's own separate safety/reward
    # concern: no decoded neighbor is NOT proof of safe travel.


def test_hello110_airtime_and_real_data_accounted_together():
    world=make_world(envs=2)
    motion=wp.zeros((2,6,2),dtype=wp.float32,device='cpu')
    send_gcs=wp.ones((2,6),dtype=wp.int32,device='cpu')
    for _ in range(3):
        world.step_hello_power(motion,send_gcs,torch.full((2,6),.5))
    hello=world.network.data['hello_tx_airtime_us'].numpy()[:,:6]
    assert bool((hello==2*440).all())  # 2 HELLO x 110 bytes x 4us/B
    assert int(world.network.data['stats_gcs'].numpy().sum())>0
    assert int(world.network.data['pdr_gcs_received'].numpy().sum())>0
    # In steady states, delta is (P_hello-0.1)/0.2 * airtime.
    np.testing.assert_allclose(
        world.network.data['hello_extra_energy_j'].numpy()[:,:6],
        (0.5-0.1)/0.2*hello*1e-6,rtol=1e-5,atol=1e-8,
    )
    assert not world.network.data['overflow'].numpy().any()
