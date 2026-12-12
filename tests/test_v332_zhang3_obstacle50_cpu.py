"""V332 Zhang Drones 2024 3D/obstacle, source HELLO90, MATD3 50D.

Tests exercise a bounded CPU geometry oracle and encoder parity; GPU is unproven.
"""
import numpy as np
import pytest
import torch
import warp as wp

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import actor_observation_dim_v277, encode_actor_observation_v277

MODE='zhang_obstacle3_50'


def _world(envs=2):
    from scripts.gpu.train_fullflow_v332 import SCENARIO, canonical_network_overrides
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=envs,device='cpu',seed=44,
        **canonical_network_overrides(), zhang_force_action=True,
        zhang_reward_no_shield=True,strict_braking_terminate=False,emit_pooled_observation=False)
    return WarpParallelMissionV80(p)


def test_frozen_profile_uses_source_hello90_three_obstacle_scalars():
    from scripts.gpu import train_fullflow_v332
    assert train_fullflow_v332.verify_profile_source()['profile']=='V332_MATD3_DSDV_A2A_ONE_FLOW'
    cmd=train_fullflow_v332.build_command(['--smoke','--output','/tmp/v332-unused.json'])
    assert '--canonical-v332' in cmd and '--canonical-v331' not in cmd
    assert cmd[cmd.index('--actor-observation-mode')+1]==MODE
    assert actor_observation_dim_v277(514,MODE,3)==50
    with pytest.raises(ValueError): actor_observation_dim_v277(549,MODE,3)


def test_encoder_three_features_matches_torch_numpy_and_preserves_old_60d():
    raw=np.zeros((2,6,514),dtype=np.float32);raw[...,4]=1.;raw[...,9]=0.25
    masks=np.zeros((2,6,3),dtype=np.float32);masks[...,0]=1
    ds=np.zeros((2,6,2),dtype=np.float32);ds[...,0]=.35;ds[...,1]=.55
    triples=np.zeros((2,6,30),dtype=np.float32)
    triples[...,0:3]=[.05,-.07,.02]
    triples[...,3:6]=[.1,.1,.11]
    a=encode_actor_observation_v277(raw,masks,MODE,local_ds=ds,building_fov=triples)
    b=encode_actor_observation_v277(torch.tensor(raw),torch.tensor(masks),MODE,
                                    local_ds=torch.tensor(ds),building_fov=torch.tensor(triples))
    assert a.shape==(2,6,50)
    np.testing.assert_allclose(a,b.numpy(),rtol=0,atol=0)
    np.testing.assert_allclose(a[...,14:17],np.broadcast_to(np.array([.35,.55,.25]),(2,6,3)),atol=1e-7)
    np.testing.assert_allclose(a[...,17:47],triples,atol=0)
    np.testing.assert_array_equal(a[...,-3:],masks)


@pytest.mark.parametrize('corruption',['wrong_shape','bad_distance','bad_coords','nan'])
def test_invalid_triples_fail_closed(corruption):
    raw=np.zeros((1,6,514),np.float32);mask=np.zeros((1,6,3),np.float32);mask[...,0]=1
    ds=np.zeros((1,6,2),np.float32);tr=np.zeros((1,6,30),np.float32)
    tr[...,0:3]=[.01,.02,.03]
    if corruption=='wrong_shape': tr=tr[...,:29]
    if corruption=='bad_distance': tr[...,0]=-.01
    if corruption=='bad_coords':tr[...,1]=1.5
    if corruption=='nan':tr[...,0]=np.nan
    with pytest.raises(ValueError):
        encode_actor_observation_v277(raw,mask,MODE,local_ds=ds,building_fov=tr)


def test_footprint_detection_distance_to_boundary_compaction_and_padding_cpu():
    from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
    world=_world(envs=2)
    p=wp.to_torch(world.buffers['positions']);b=wp.to_torch(world.build_wp)
    b[:,:2]=-1000.
    # 50m sensing radius measured from edge, not center.
    b[0,:4]=torch.tensor([200.,200.,40.,-50.])
    b[1,:4]=torch.tensor([150.,200.,5.,-5.])
    b[world.b_stride,:4]=torch.tensor([200.,200.,40.,-50.])
    p[0,0,:2]=torch.tensor([110.,200.])
    p[1,0,:2]=torch.tensor([109.,200.])
    got=obstacle3_from_world_v332(world,learner_device='cpu').numpy()
    assert got.shape==(2,6,30)
    # Closest center first: (150,200), then (200,200)
    np.testing.assert_allclose(got[0,0,:6], [.035,-.04,0., .05,-.09,0.],rtol=0,atol=1e-6)
    np.testing.assert_array_equal(got[0,0,6:],0.)
    np.testing.assert_array_equal(got[1,0],0.)


def test_cpu_randomized_geometry_oracle_10_rectangles():
    from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
    w=_world(envs=3);rng=np.random.default_rng(3313)
    b=np.zeros((3,10,4),dtype=np.float32)
    b[...,:2]=rng.uniform(110,900,(3,10,2))
    b[...,2]=rng.uniform(35,70,(3,10))
    b[...,3]=-rng.uniform(35,70,(3,10))
    pos=rng.uniform(0,1000,(3,6,2)).astype(np.float32)
    bt=wp.to_torch(w.build_wp)
    for e in range(3):bt[e*w.b_stride:e*w.b_stride+10,:4].copy_(torch.from_numpy(b[e]))
    wp.to_torch(w.buffers['positions'])[:,:6,:2].copy_(torch.from_numpy(pos))
    got=obstacle3_from_world_v332(w,learner_device='cpu').numpy()
    ref=np.zeros_like(got)
    for e in range(3):
        for u in range(6):
            rec=[];x,y=map(float,pos[e,u])
            for j,(bx,by,hx,ny) in enumerate(b[e]):
                dx=x-float(bx);dy=y-float(by)
                edge=np.hypot(max(abs(dx)-float(hx),0),max(abs(dy)-float(-ny),0))
                if edge<=50.:
                    rec.append((dx**2+dy**2,j,edge/1000.,dx/1000.,dy/1000.))
            rec.sort()
            for k,(_,_,d,dx,dy) in enumerate(rec):ref[e,u,3*k:3*k+3]=[d,dx,dy]
    np.testing.assert_allclose(got,ref,rtol=0,atol=1e-6)


def test_exactly_centered_obstacle_zero_triple_is_legal_even_with_following_hits():
    """Zhang-style zero padding is indistinguishable from some real obstacle hits."""
    from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
    w=_world(envs=1)
    p=wp.to_torch(w.buffers['positions']);b=wp.to_torch(w.build_wp)
    b[:,:2]=-1000.
    b[0,:4]=torch.tensor([200.,200.,10.,-10.])
    b[1,:4]=torch.tensor([225.,200.,10.,-10.])
    p[0,0,:2]=torch.tensor([200.,200.])
    got=obstacle3_from_world_v332(w,learner_device='cpu')
    torch.testing.assert_close(got[0,0,:3],torch.zeros(3))
    assert float(got[0,0,3])>0
    raw=torch.zeros((1,6,514));raw[...,4]=1
    mask=torch.zeros((1,6,3));mask[...,0]=1
    ds=torch.tensor([.3,.5]).expand(1,6,2).clone()
    obs=encode_actor_observation_v277(raw,mask,MODE,local_ds=ds,building_fov=got)
    assert obs.shape==(1,6,50)


def test_heldout_uses_same_50d_sensor_and_upstream_network_cpu():
    """Deterministic untrained stub only tests evaluation wiring, not quality."""
    from scripts.gpu.episode_metrics_v87 import evaluate_policy_heldout
    from scripts.gpu.train_fullflow_v332 import SCENARIO
    from uav_network.algorithms.core.action_types import Action

    class NoOpPolicy:
        def act_batch(self, obs, deterministic=False, return_tensors=False):
            assert deterministic and return_tensors
            assert tuple(obs.shape) == (2, 6, 50)
            return Action(torch.zeros((2,6,2),dtype=torch.float32),
                          torch.zeros((2,6),dtype=torch.long))

    result=evaluate_policy_heldout(
        NoOpPolicy(),SCENARIO,('w_loc_team=0.0','exploration_reward_mode=ds_ignorance'),
        episodes=2,eval_seed=10044,horizon=5,world_device='cpu',learner_device='cpu',
        actor_observation_mode=MODE,zhang_force_action=True,zhang_reward_no_shield=True,
        zhang_reward_align_v288=True,uavnetsim_warp_a2a_v298=True,e2e_window=1,
        production_v313=True,
    )
    assert result['eval_episodes_requested']==2
    assert result['completed_episodes']==2
    assert result['overflow_checked_steps']==5
    assert result['network_profile']=='V313_DSDV_A2A_CANONICAL'


def test_entire_obstacle_triple_is_fov_gated_when_entering_and_leaving():
    """No out-of-FoV distance OR coordinates: the 3 scalars share one FoV gate.

    A building whose *center* is out of sight but footprint intersects the
    circular sensor is intentionally recognized in this rectangular adaptation.
    Each observation recomputes visibility (no retained center oracle).
    """
    from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
    world=_world(envs=1)
    positions=wp.to_torch(world.buffers['positions'])
    builds=wp.to_torch(world.build_wp)
    builds[:,:2]=-1000.  # all remaining 9 buildings are out of FoV
    builds[0,:4]=torch.tensor([200.,200.,40.,-50.])

    def read(x):
        positions[0,0,:2]=torch.tensor([x,200.])
        # Check *full* triple, and check every other slot remains masked.
        return obstacle3_from_world_v332(world,learner_device='cpu')[0,0].clone()

    before=read(109.)  # edge distance 51m; no part of building in FoV
    torch.testing.assert_close(before,torch.zeros(30))

    at_boundary=read(110.)  # edge distance exactly 50m, center 90m away
    torch.testing.assert_close(at_boundary[:3],torch.tensor([.05,-.09,0.]),atol=1e-6,rtol=0)
    torch.testing.assert_close(at_boundary[3:],torch.zeros(27))

    inside=read(130.)  # edge distance 30m, relative center changes
    torch.testing.assert_close(inside[:3],torch.tensor([.03,-.07,0.]),atol=1e-6,rtol=0)

    after=read(109.)  # leaving FoV must erase all three values this step
    torch.testing.assert_close(after,torch.zeros(30))

    # Other UAV is out of range at the SAME moment; no global-geometry leak.
    positions[0,1,:2]=torch.tensor([20.,20.])
    positions[0,0,:2]=torch.tensor([110.,200.])
    all_uavs=obstacle3_from_world_v332(world,learner_device='cpu').clone()
    torch.testing.assert_close(all_uavs[0,0,:3],at_boundary[:3])
    torch.testing.assert_close(all_uavs[0,1],torch.zeros(30))


def test_fov_mask_does_not_reuse_prior_environment_or_previous_detection():
    """The same geometry is visible in one world and masked in another."""
    from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
    world=_world(envs=2)
    positions=wp.to_torch(world.buffers['positions'])
    builds=wp.to_torch(world.build_wp)
    builds[:,:2]=-1000.
    builds[0,:4]=torch.tensor([200.,200.,40.,-50.])
    builds[world.b_stride,:4]=torch.tensor([200.,200.,40.,-50.])
    positions[0,0,:2]=torch.tensor([110.,200.])
    positions[1,0,:2]=torch.tensor([109.,200.])
    got=obstacle3_from_world_v332(world,learner_device='cpu').clone()
    torch.testing.assert_close(got[0,0,:3],torch.tensor([.05,-.09,0.]),atol=1e-6,rtol=0)
    torch.testing.assert_close(got[1,0],torch.zeros(30))
    # After switching which world sees it, no persistent observation remains.
    positions[0,0,:2]=torch.tensor([109.,200.])
    positions[1,0,:2]=torch.tensor([110.,200.])
    swapped=obstacle3_from_world_v332(world,learner_device='cpu').clone()
    torch.testing.assert_close(swapped[0,0],torch.zeros(30))
    torch.testing.assert_close(swapped[1,0,:3],torch.tensor([.05,-.09,0.]),atol=1e-6,rtol=0)
