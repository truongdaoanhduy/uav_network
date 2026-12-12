"""V334 scientific change: delta-speed cap 8m/s per 1s tick, vmax=40m/s.

V333 source remains unchanged. Peer FoV200/Actor65/network same as V333.
"""
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80


def _world(envs=2):
    from scripts.gpu.train_fullflow_v334 import SCENARIO,canonical_network_overrides
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=envs,device='cpu',seed=44,
        **canonical_network_overrides(),zhang_force_action=True,
        zhang_reward_no_shield=True,strict_braking_terminate=False,emit_pooled_observation=False)
    return WarpParallelMissionV80(p)


def test_v334_profile_contract_only_acceleration_changed():
    from scripts.gpu import train_fullflow_v333, train_fullflow_v334
    old=train_fullflow_v333.verify_profile_source()
    new=train_fullflow_v334.verify_profile_source()
    assert old['profile']=='V333_MATD3_DSDV_A2A_ONE_FLOW'
    assert new['profile']=='V334_MATD3_DSDV_A2A_ONE_FLOW'
    cmd=train_fullflow_v334.build_command(['--smoke','--output','/tmp/v334-smoke-dummy.json'])
    assert '--canonical-v334' in cmd and '--canonical-v333' not in cmd
    assert cmd[cmd.index('--actor-observation-mode')+1]=='zhang_obstacle_peer65'
    w=_world(2)
    assert w.params.v_max_mps==40. and w.params.dt_s==1. and w.params.a_max_mps2==8.
    assert w.params.uav_safe_distance_m==50.
    assert w.network.dims.enable_peer_telemetry==0
    assert train_fullflow_v334.PROFILE.actor_obs==train_fullflow_v333.PROFILE.actor_obs
    assert train_fullflow_v334.LEARNER.read_bytes()==train_fullflow_v333.LEARNER.read_bytes()
    from zhang_xue.gpu.zhang_peer_fov_v333 import PEER_SENSOR_RADIUS_M_V333
    assert PEER_SENSOR_RADIUS_M_V333==200.


def test_delta_velocity_limit_8_and_speed40_in_real_world_tick():
    w=_world(8)
    pos=wp.to_torch(w.buffers['positions']);vel=wp.to_torch(w.buffers['velocities'])
    before_p=pos[:,:6,:2].clone();before_v=vel[:,:6,:2].clone()
    ctrl=torch.ones((8,6,2),dtype=torch.float32)
    dest=torch.zeros((8,6),dtype=torch.int32)
    w.step(wp.from_torch(ctrl,dtype=wp.float32),wp.from_torch(dest,dtype=wp.int32))
    after_p=wp.to_torch(w.buffers['positions'])[:,:6,:2]
    after_v=wp.to_torch(w.buffers['velocities'])[:,:6,:2]
    assert float((after_v-before_v).norm(dim=-1).max())<=8.001
    assert float(after_v.norm(dim=-1).max())<=40.001
    assert float((after_p-before_p).norm(dim=-1).max())<=40.001
    assert float((after_p-before_p).norm(dim=-1).max())>0.


def test_continuous_action_velocity_ramp_and_brake_in_warp_kernel():
    from zhang_xue.gpu.kernels.mission_v80_shield import _candidate_v80_unfailed
    w=_world(2)
    vel=wp.to_torch(w.buffers['velocities']);vel[:,:,:2].zero_()
    action=torch.zeros_like(wp.to_torch(w.buffers['candidates']))
    action[:,:,:2]=torch.tensor([1.,0.])
    controls=wp.from_torch(action.contiguous(),dtype=wp.float32)
    candidate=w.buffers['candidates']
    failed=wp.to_torch(w.buffers['step_blocked']);failed.zero_()
    def execute():
        w._launch(_candidate_v80_unfailed,(w.envs,6),[
            controls,w.buffers['velocities'],candidate,1.0,40.0,8.0,0,3,w.buffers['step_blocked']])
        new=wp.to_torch(candidate)[:,:6,:2].clone()
        dv=(new-vel[:,:6,:2]).norm(dim=-1)
        assert float(dv.max())<=8.001
        vel[:,:6,:2].copy_(new)
        return float(vel[0,0,:2].norm())
    acceleration=[execute() for _ in range(7)]
    np.testing.assert_allclose(acceleration,[8,16,24,32,40,40,40],rtol=0,atol=1e-5)
    action[:,:,:2]=torch.tensor([-1.,0.]);controls=wp.from_torch(action.contiguous(),dtype=wp.float32)
    braking=[execute() for _ in range(5)]
    np.testing.assert_allclose(braking,[32,24,16,8,0],rtol=0,atol=1e-5)


def test_train_and_eval_keep_65d_and_original_network():
    from scripts.gpu.episode_metrics_v87 import evaluate_policy_heldout
    from scripts.gpu.train_fullflow_v334 import SCENARIO
    from uav_network.algorithms.core.action_types import Action
    class NoOp:
        def act_batch(self,obs,deterministic=False,return_tensors=False):
            assert deterministic and return_tensors and tuple(obs.shape)==(2,6,65)
            return Action(torch.zeros((2,6,2)),torch.zeros((2,6),dtype=torch.long))
    r=evaluate_policy_heldout(NoOp(),SCENARIO,('w_loc_team=0.0','exploration_reward_mode=ds_ignorance'),
        episodes=2,eval_seed=10044,horizon=5,world_device='cpu',learner_device='cpu',
        actor_observation_mode='zhang_obstacle_peer65',zhang_force_action=True,
        zhang_reward_no_shield=True,zhang_reward_align_v288=True,
        uavnetsim_warp_a2a_v298=True,e2e_window=1,production_v313=True)
    assert r['completed_episodes']==2
    assert r['overflow_checked_steps']==5
    assert r['network_profile']=='V313_DSDV_A2A_CANONICAL'


def test_v334_changes_only_acceleration_relative_to_v333_in_effective_world_params():
    """Prevent accidental drift in communications, FoV, rewards or counts."""
    from scripts.gpu import train_fullflow_v333, train_fullflow_v334
    def params(profile):
        return GPUWorldV80Params.from_yaml(
            profile.SCENARIO,envs=2,device='cpu',seed=44,
            **profile.canonical_network_overrides(),zhang_force_action=True,
            zhang_reward_no_shield=True,strict_braking_terminate=False,
            emit_pooled_observation=False)
    a,b=vars(params(train_fullflow_v333)),vars(params(train_fullflow_v334))
    differences={k:(a.get(k),b.get(k)) for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}
    assert differences=={'a_max_mps2':(5.0,8.0)}
