"""Red/green high-risk V338–V346 invariants found by V347 self-review."""
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
from scripts.gpu.network_peer_observation_v347 import network_actor85_by_recipient_id_v347
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from uav_network.algorithms.baselines.hybrid_matd3_v342 import HybridMATD3V342


def _actor_obs(dim, batch=32):
    o=torch.zeros((batch,6,dim),dtype=torch.float32)
    o[...,9]=1
    o[...,-8]=1
    o[...,-1]=1
    for i in range(6):o[:,i,-8+i+1]=0
    return o


@pytest.mark.parametrize('cls,dim',[(HybridMATD3V342,93),(HybridMATD3V344,95)])
def test_real_executed_force_equals_replay_and_target_force(cls,dim):
    model=cls(obs_dim=dim,seed=44)
    observation=_actor_obs(dim)
    # In old pilots actor output was component-clipped [-1,1] but had
    # ||XY|| > 1, while V283 Warp force decoder renormalizes it again.
    action=model.act(observation,epsilon=0,noise_std=3)
    assert bool((torch.linalg.vector_norm(action['continuous'][...,:2],dim=-1)<=1.00001).all())
    # The critic target and differentiable actor path should use precisely
    # the same admissible XY disk as the executed environment force.
    with torch.no_grad():
        target=model._target_actions(observation)
    assert bool((torch.linalg.vector_norm(target[...,:2],dim=-1)<=1.00001).all())
    assert bool((action['continuous'].abs()<=1).all())


def test_decoded_hello_slots_are_recipient_id_stable_not_nearest_first():
    w=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    s=w.network.data
    now=int(s['now'].numpy()[0])
    stamp=wp.to_torch(s['hello_rx_at_us'])
    stamp[0,0,:6]=-1
    pose=wp.to_torch(s['hello_rx_pose'])
    own=wp.to_torch(w.buffers['positions'])[0,0,:2].clone()
    # UAV1 farther than UAV3. A nearest-first ranking would swap 1 and 3,
    # leaving the hybrid Actor unable to map 35D telemetry to action 2 or 4.
    stamp[0,0,1]=now
    stamp[0,0,3]=now
    pose[0,0,1,:]=torch.tensor([float(own[0])+200,float(own[1]),0,0])
    pose[0,0,3,:]=torch.tensor([float(own[0])+10,float(own[1]),0,0])
    w._observe()
    o=network_actor85_by_recipient_id_v347(w)
    slots=o[0,0,-38:-3].reshape(5,7)
    assert bool(slots[0,4]==1), 'fixed slot0 must represent UAV1'
    assert bool(slots[2,4]==1), 'fixed slot2 must represent UAV3'
    assert float(slots[0,0])==pytest.approx(.2,abs=.0001)
    assert float(slots[2,0])==pytest.approx(.01,abs=.0001)
    assert bool((slots[[1,3,4],4]==0).all())


def test_invalid_hello_power_does_not_mutate_data_power_setting():
    w=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    previous=w.network.data['data_power_setting'].numpy().copy()
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    data=torch.full((1,6),.5)
    bad_hello=torch.full((1,6),.6)
    with pytest.raises(ValueError,match='HELLO power'):
        w.step_radio_power(xy,dest,bad_hello,data)
    np.testing.assert_array_equal(w.network.data['data_power_setting'].numpy(),previous)


def test_recipient_mask_sees_sensing_already_refreshed_by_world_observe():
    from scripts.gpu.recipient_world_v341 import recipient_mask_v341
    from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67_unfailed
    w=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    motion=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    silent=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    power=torch.full((1,6),.1)
    w.step_radio_power(motion,silent,power,power)
    # _observe() updates dirty_dest after sensing in the real world.
    dirty=w.network.data['dirty_dest'].numpy().copy()
    assert int(dirty.sum())>0
    mask=recipient_mask_v341(w)
    np.testing.assert_array_equal(w.network.data['dirty_dest'].numpy(),dirty)
    assert bool(mask[...,7].any())
    # Independent recomputation confirms end-of-step cache was current.
    w._launch(compute_dirty_dest_v67_unfailed,(w.envs,6,7),[
        w.network.state,w.network.dims,w.buffers['step_blocked']])
    np.testing.assert_array_equal(w.network.data['dirty_dest'].numpy(),dirty)


def test_v347_neighbor_identity_cache_stays_private_and_expires():
    from zhang_xue.gpu.state_v67 import ROUTE_TTL_US
    w=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    stamps=wp.to_torch(w.network.data['hello_rx_at_us'])
    pose=wp.to_torch(w.network.data['hello_rx_pose'])
    stamps[0,0,:6]=-1
    now=int(w.network.data['now'].numpy()[0])
    stamps[0,0,2]=now
    own=wp.to_torch(w.buffers['positions'])[0,0,:2].clone()
    pose[0,0,2,:]=torch.tensor([float(own[0])+50,float(own[1])+20,3.,4.])
    a=network_actor85_by_recipient_id_v347(w)[0,0,-38:-3].reshape(5,7)
    assert a[1,4]==1  # self UAV0 -> slot1 is sender UAV2
    assert bool((a[[0,2,3,4],4]==0).all())
    # Mutating another UAV's simulation truth cannot change received HELLO.
    wp.to_torch(w.buffers['positions'])[0,2,:2]+=450.
    b=network_actor85_by_recipient_id_v347(w)[0,0,-38:-3].reshape(5,7)
    torch.testing.assert_close(a,b)
    wp.to_torch(w.network.data['now'])[0]+=ROUTE_TTL_US+1
    c=network_actor85_by_recipient_id_v347(w)[0,0,-38:-3].reshape(5,7)
    assert bool((c[:,4]==0).all())
    assert bool((c[:,5]==1).all())
    assert bool((c[:,6]==1).all())


def test_v347_replay_cannot_store_uncalibrated_xy_execution():
    for cls,dim in ((HybridMATD3V342,93),(HybridMATD3V344,95)):
        model=cls(obs_dim=dim,seed=44)
        o=_actor_obs(dim,batch=4)
        chosen=model.act(o,deterministic=True)
        bad=chosen['continuous'].clone()
        bad[:,:,:2]=1.0
        example={'observation':o,'next_observation':o.clone(),
                 'continuous':bad,'one_hot':chosen['one_hot'],
                 'reward':torch.zeros(4),'terminated':torch.zeros(4)}
        with pytest.raises(ValueError,match='unexecuted out-of-disk'):
            model.update(example)
