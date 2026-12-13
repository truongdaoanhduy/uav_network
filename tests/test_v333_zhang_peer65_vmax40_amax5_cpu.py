"""V333: speed <=40m/s, dv<=5m/s each 1s step; local peer radius200m."""
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import actor_observation_dim_v277,encode_actor_observation_v277

MODE='zhang_obstacle_peer65'

def _world(envs=2):
    from scripts.gpu.train_fullflow_v333 import SCENARIO,canonical_network_overrides
    params=GPUWorldV80Params.from_yaml(SCENARIO,envs=envs,device='cpu',seed=44,
        **canonical_network_overrides(),zhang_force_action=True,
        zhang_reward_no_shield=True,strict_braking_terminate=False,emit_pooled_observation=False)
    return WarpParallelMissionV80(params)


def test_frozen_identity_and_config():
    from scripts.gpu import train_fullflow_v333
    assert train_fullflow_v333.verify_profile_source()['profile']=='V333_MATD3_DSDV_A2A_ONE_FLOW'
    c=train_fullflow_v333.build_command(['--smoke','--output','/tmp/v333-demo.json'])
    assert '--canonical-v333' in c and '--canonical-v332' not in c
    assert c[c.index('--actor-observation-mode')+1]==MODE
    w=_world(2)
    assert w.params.v_max_mps==40.0 and w.params.dt_s==1.0
    assert w.params.a_max_mps2==5.0
    assert w.params.uav_safe_distance_m==50.0
    assert actor_observation_dim_v277(514,MODE,3)==65
    with pytest.raises(ValueError):actor_observation_dim_v277(549,MODE,3)


def test_peer_sensor_fov_boundary_slots_and_no_oracle():
    from zhang_xue.gpu.zhang_peer_fov_v333 import peer_fov_from_world_v333
    w=_world(2);p=wp.to_torch(w.buffers['positions'])
    p[:,:,:2]=torch.tensor([900.,900.]);p[0,0,:2]=torch.tensor([100.,100.]);p[1,0,:2]=torch.tensor([100.,100.])
    p[0,1,:2]=torch.tensor([300.,100.]) # r=200, visible for UAV0, slot for agent1 =first
    p[0,2,:2]=torch.tensor([301.,100.]) # r=201, invisible
    p[1,1,:2]=torch.tensor([301.,100.]) # same peer in env1 out of FoV
    x=peer_fov_from_world_v333(w,learner_device='cpu')
    assert x.shape==(2,6,15)
    torch.testing.assert_close(x[0,0,:3],torch.tensor([.2,-.2,0.]),rtol=0,atol=1e-6)
    torch.testing.assert_close(x[1,0],torch.zeros(15))
    torch.testing.assert_close(x[0,0,3:],torch.zeros(12))
    torch.testing.assert_close(x[0,1,:3],torch.tensor([.2,.2,0.]),rtol=0,atol=1e-6)
    # Losing visibility immediately zeroes ALL three fields (including coordinates).
    p[0,1,0]=301.
    torch.testing.assert_close(peer_fov_from_world_v333(w,learner_device='cpu')[0,0],torch.zeros(15))
    # No source-HELLO pose required for the local perception model.
    assert w.network.dims.enable_peer_telemetry==0


def test_encoder_numpy_torch_and_mask_errors():
    raw=np.zeros((2,6,514),np.float32);raw[...,4]=1;raw[...,9]=.1
    ds=np.zeros((2,6,2),np.float32);ds[...,0]=.3;ds[...,1]=.6
    mask=np.zeros((2,6,3),np.float32);mask[...,0]=1
    rect=np.zeros((2,6,30),np.float32);rect[...,0:3]=[.01,.02,-.03]
    peer=np.zeros((2,6,15),np.float32);peer[...,0:3]=[.04,-.04,0]
    a=encode_actor_observation_v277(raw,mask,MODE,local_ds=ds,building_fov=rect,peer_fov=peer)
    b=encode_actor_observation_v277(torch.from_numpy(raw),torch.from_numpy(mask),MODE,
        local_ds=torch.from_numpy(ds),building_fov=torch.from_numpy(rect),peer_fov=torch.from_numpy(peer))
    assert a.shape==(2,6,65)
    np.testing.assert_allclose(a,b.numpy(),atol=0,rtol=0)
    np.testing.assert_allclose(a[...,17:47],rect,atol=0)
    np.testing.assert_allclose(a[...,47:62],peer,atol=0)
    np.testing.assert_allclose(a[...,-3:],mask,atol=0)
    with pytest.raises(ValueError): encode_actor_observation_v277(raw,mask,MODE,local_ds=ds,building_fov=rect)
    with pytest.raises(ValueError): encode_actor_observation_v277(raw,mask,MODE,local_ds=ds,building_fov=rect,peer_fov=peer[...,:14])
    bad=peer.copy();bad[...,0]=np.nan
    with pytest.raises(ValueError): encode_actor_observation_v277(raw,mask,MODE,local_ds=ds,building_fov=rect,peer_fov=bad)


def test_max_speed40_and_max_delta_speed5_per_one_second_step():
    """Absolute speed can accumulate beyond 5; velocity *change* cannot."""
    w=_world(8)
    pos=wp.to_torch(w.buffers['positions']);vel=wp.to_torch(w.buffers['velocities'])
    before_pos=pos[:,:6,:2].clone();before_vel=vel[:,:6,:2].clone()
    ctrl=torch.ones((8,6,2),dtype=torch.float32)
    dest=torch.zeros((8,6),dtype=torch.int32)
    w.step(wp.from_torch(ctrl,dtype=wp.float32),wp.from_torch(dest,dtype=wp.int32))
    after_pos=wp.to_torch(w.buffers['positions'])[:,:6,:2]
    after_vel=wp.to_torch(w.buffers['velocities'])[:,:6,:2]
    delta_v=(after_vel-before_vel).norm(dim=-1)
    speed=after_vel.norm(dim=-1)
    assert float(delta_v.max())<=5.001
    assert float(speed.max())<=40.001
    # Since dt=1 second, displacement tracks POST-action velocity, not
    # a global 5m/step clamp when accumulated speed becomes >5m/s.
    disp=(after_pos-before_pos).norm(dim=-1)
    assert float(disp.max())<=40.001
    assert float(disp.max())>0


def test_force_kernel_accelerates_by_5ms_and_caps_at_40ms():
    """Verify 8 step ramp: 5,10,...,40m/s, then saturated; no reward shield."""
    from zhang_xue.gpu.kernels.mission_v80_shield import _candidate_v80_unfailed
    w=_world(2)
    velocity=wp.to_torch(w.buffers['velocities'])
    velocity[:,:,:2].zero_()
    actions=wp.to_torch(w.buffers['candidates']).clone()
    actions[:,:,:2]=torch.tensor([1.,0.])
    control=wp.from_torch(actions.contiguous(),dtype=wp.float32)
    candidate=w.buffers['candidates']
    failed=wp.to_torch(w.buffers['step_blocked']);failed.zero_()
    speed_trace=[]
    for i in range(10):
        w._launch(_candidate_v80_unfailed,(w.envs,6),[
            control,w.buffers['velocities'],candidate,1.0,40.0,5.0,0,3,
            w.buffers['step_blocked']])
        velocity[:,:6,:2].copy_(wp.to_torch(candidate)[:,:6,:2])
        speed_trace.append(float(velocity[0,0,:2].norm()))
    np.testing.assert_allclose(speed_trace,[5,10,15,20,25,30,35,40,40,40],atol=1e-5,rtol=0)


def test_peer_fov_randomized_numpy_oracle_per_agent_and_world():
    """Compare independent analytic 2D distance gating to local Warp kernel."""
    from zhang_xue.gpu.zhang_peer_fov_v333 import peer_fov_from_world_v333
    w=_world(4)
    rng=np.random.default_rng(333)
    poses=rng.uniform(0.,1000.,(4,6,2)).astype(np.float32)
    wp.to_torch(w.buffers['positions'])[:,:6,:2].copy_(torch.from_numpy(poses))
    obs=peer_fov_from_world_v333(w,learner_device='cpu').numpy()
    ref=np.zeros((4,6,15),dtype=np.float32)
    for e in range(4):
        for u in range(6):
            peer_ids=[j for j in range(6) if j!=u]
            for k,j in enumerate(peer_ids):
                dx=float(poses[e,u,0]-poses[e,j,0])
                dy=float(poses[e,u,1]-poses[e,j,1])
                d=np.hypot(dx,dy)
                if d<=200.:
                    ref[e,u,3*k:3*k+3]=[d/1000.,dx/1000.,dy/1000.]
    np.testing.assert_allclose(obs,ref,atol=1e-6,rtol=0)


def test_heldout_uses_same_peer65_as_training_without_hello_telemetry():
    from scripts.gpu.episode_metrics_v87 import evaluate_policy_heldout
    from scripts.gpu.train_fullflow_v333 import SCENARIO
    from uav_network.algorithms.core.action_types import Action

    class NoOpPolicy:
        def act_batch(self, obs, deterministic=False, return_tensors=False):
            assert deterministic and return_tensors
            assert tuple(obs.shape)==(2,6,65)
            return Action(torch.zeros((2,6,2),dtype=torch.float32),
                          torch.zeros((2,6),dtype=torch.long))

    result=evaluate_policy_heldout(
        NoOpPolicy(),SCENARIO,('w_loc_team=0.0','exploration_reward_mode=ds_ignorance'),
        episodes=2,eval_seed=10044,horizon=5,world_device='cpu',learner_device='cpu',
        actor_observation_mode=MODE,zhang_force_action=True,zhang_reward_no_shield=True,
        zhang_reward_align_v288=True,uavnetsim_warp_a2a_v298=True,e2e_window=1,
        production_v313=True)
    assert result['eval_episodes_requested']==2
    assert result['completed_episodes']==2
    assert result['overflow_checked_steps']==5
    assert result['network_profile']=='V313_DSDV_A2A_CANONICAL'
