"""V336: height-only change updates target, obstacle and peer FoV deterministically."""
import math
import numpy as np
import torch
import warp as wp
import pytest
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.gpu.zhang_peer_fov_v333 import peer_fov_from_world_v333
from zhang_xue.gpu.zhang_peer_fov_v336 import peer_fov_from_world_v336
from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332


def params(alt=100.,envs=2):
    from scripts.gpu.train_fullflow_v336 import SCENARIO,canonical_network_overrides
    scene=load_scenario(SCENARIO,(f'uav_alt_m={alt}',))
    return GPUWorldV80Params.from_scenario(scene,envs=envs,device='cpu',seed=44,
        **canonical_network_overrides(),zhang_force_action=True,
        zhang_reward_no_shield=True,strict_braking_terminate=False,emit_pooled_observation=False)


def test_altitude_is_only_explicit_yaml_change_relative_to_v334():
    from scripts.gpu import train_fullflow_v334,train_fullflow_v336
    a=load_scenario(train_fullflow_v334.SCENARIO)
    b=load_scenario(train_fullflow_v336.SCENARIO)
    aa,bb=vars(a),vars(b)
    diff={k:(aa[k],bb[k]) for k in aa if aa[k]!=bb[k]}
    assert diff=={'uav_alt_m':(50.,100.),'fov_radius_m':(50.,100.)}
    assert (b.pd,b.pf)==(.9,.1)
    assert b.sensor_fov_half_angle_deg==45.0
    assert (b.v_max_mps,b.a_max_mps2)==(40.,8.)
    assert train_fullflow_v336.LEARNER.read_bytes()==train_fullflow_v334.LEARNER.read_bytes()
    assert train_fullflow_v336.verify_profile_source()['profile']=='V336_MATD3_DSDV_A2A_ONE_FLOW'
    c=train_fullflow_v336.build_command(['--smoke','--output','/tmp/v336-not-started.json'])
    assert '--canonical-v336' in c and '--canonical-v334' not in c
    assert c[c.index('--actor-observation-mode')+1]=='zhang_obstacle_peer65'


@pytest.mark.parametrize('h,expected_target,expected_peer',[(50.,50.,50.),(75.,75.,75.),(100.,100.,100.)])
def test_peer_fov_scales_with_just_altitude(h,expected_target,expected_peer):
    p=params(h,envs=1)
    assert math.isclose(p.fov_radius_m,expected_target,abs_tol=1e-5)
    w=WarpParallelMissionV80(p)
    xyz=wp.to_torch(w.buffers['positions'])
    xyz[0,0,:2]=torch.tensor([100.,100.])
    xyz[0,1,:2]=torch.tensor([100.+expected_peer,100.])
    xyz[0,2:6,:2]=torch.tensor([900.,900.])
    visible=peer_fov_from_world_v336(w,learner_device='cpu')
    assert math.isclose(float(visible[0,0,0]),expected_peer/1000,abs_tol=1e-5)
    xyz[0,1,0]+=1.
    invisible=peer_fov_from_world_v336(w,learner_device='cpu')
    torch.testing.assert_close(invisible[0,0,:3],torch.ones(3))


def test_building_fov_is_100m_at_height100_without_another_config_knob():
    w=WarpParallelMissionV80(params(100.,envs=1))
    xyz=wp.to_torch(w.buffers['positions']);b=wp.to_torch(w.build_wp)
    xyz[0,0,:2]=torch.tensor([160.,500.]);b[:,:2]=-1000.
    b[0,:4]=torch.tensor([300.,500.,40.,-40.])
    # 100m from rectangle nearest edge; 50m baseline would not see it
    visible=obstacle3_from_world_v332(w,learner_device='cpu')[0,0,:3]
    torch.testing.assert_close(visible,torch.tensor([.1,-.14,0.]),atol=1e-5,rtol=0)
    xyz[0,0,0]=159.
    missing=obstacle3_from_world_v332(w,learner_device='cpu')[0,0]
    torch.testing.assert_close(missing,torch.zeros(30))


def test_sensing_kernel_observes_cell_inside_new_100m_not_old_50m():
    from zhang_xue.gpu.kernels.sensing_v267 import _sense_visible_radius_v267
    w=WarpParallelMissionV80(params(100.,envs=1))
    xyz=wp.to_torch(w.buffers['positions']);xyz[0,0,:3]=torch.tensor([525.,525.,100.])
    w._launch(_sense_visible_radius_v267,(1,6),[
        w.network.state,w.buffers['positions'],w.buffers['truth'],w.buffers['episode_step'],
        w.buffers['episode_id'],w.buffers['battery'],w.buffers['unsafe_mask'],
        w.buffers['failed'],w.build_wp,0,int(w.b_stride),44,.9,.1,0.,1,0,100.,int(w.params.scene_v240)])
    ledger=wp.to_torch(w.network.data['ledger_gen'])
    assert int(ledger[0,0,0,11*20+11])>=0


def test_v336_actual_world100m_and_heldout_same_65d():
    from scripts.gpu.episode_metrics_v87 import evaluate_policy_heldout
    from scripts.gpu.train_fullflow_v336 import SCENARIO
    from uav_network.algorithms.core.action_types import Action
    w=WarpParallelMissionV80(params(100.,envs=2))
    torch.testing.assert_close(wp.to_torch(w.buffers['positions'])[:,:6,2],torch.full((2,6),100.))
    assert w.network.dims.enable_peer_telemetry==0
    class NoOp:
        def act_batch(self,obs,deterministic=False,return_tensors=False):
            assert deterministic and return_tensors and tuple(obs.shape)==(2,6,65)
            return Action(torch.zeros((2,6,2)),torch.zeros((2,6),dtype=torch.long))
    r=evaluate_policy_heldout(NoOp(),SCENARIO,('w_loc_team=0.0','exploration_reward_mode=ds_ignorance'),
        episodes=2,eval_seed=10044,horizon=5,world_device='cpu',learner_device='cpu',
        actor_observation_mode='zhang_obstacle_peer65',zhang_force_action=True,
        zhang_reward_no_shield=True,zhang_reward_align_v288=True,
        uavnetsim_warp_a2a_v298=True,e2e_window=1,production_v313=True,
        shared_height_fov_v336=True)
    assert r['completed_episodes']==2 and r['overflow_checked_steps']==5
    assert r['network_profile']=='V313_DSDV_A2A_CANONICAL'


def test_encoder_checks_actual_altitude_derived_peer_radius_not_stale_200m():
    from zhang_xue.learners.actor_adapter import encode_actor_observation_v277
    raw=torch.zeros((1,6,514),dtype=torch.float32)
    raw[:,:,4]=1.
    mask=torch.zeros((1,6,3));mask[:,:,0]=1.
    local=torch.zeros((1,6,2));local[:,:,0]=.4;local[:,:,1]=.3
    building=torch.zeros((1,6,30))
    peer=torch.zeros((1,6,15))
    peer[0,0,:3]=torch.tensor([.095,-.095,0.])
    good=encode_actor_observation_v277(raw,mask,'zhang_obstacle_peer65',
        local_ds=local,building_fov=building,peer_fov=peer,peer_fov_radius_m=100.)
    assert good.shape==(1,6,65)
    with pytest.raises(ValueError,match='configured altitude-derived FoV'):
        encode_actor_observation_v277(raw,mask,'zhang_obstacle_peer65',
            local_ds=local,building_fov=building,peer_fov=peer,peer_fov_radius_m=50.)
    peer[0,0,:3]=torch.tensor([.101,-.101,0.])
    with pytest.raises(ValueError,match='configured altitude-derived FoV'):
        encode_actor_observation_v277(raw,mask,'zhang_obstacle_peer65',
            local_ds=local,building_fov=building,peer_fov=peer,peer_fov_radius_m=100.)


def test_historical_v334_peer200_remains_frozen_and_distinct_from_v336_100m():
    """Only the legacy 200 m radius is frozen; padding follows current D5-05."""
    from scripts.gpu.train_fullflow_v334 import SCENARIO, canonical_network_overrides
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(SCENARIO,envs=1,device='cpu',seed=44,
        **canonical_network_overrides(),zhang_force_action=True,zhang_reward_no_shield=True,
        strict_braking_terminate=False,emit_pooled_observation=False))
    positions=wp.to_torch(w.buffers['positions'])
    positions[0,0,:2]=torch.tensor([100.,100.])
    positions[0,1,:2]=torch.tensor([250.,100.])
    positions[0,2:6,:2]=torch.tensor([900.,900.])
    legacy=peer_fov_from_world_v333(w,learner_device='cpu')
    torch.testing.assert_close(legacy[0,0,:3],torch.tensor([.15,-.15,0.]))
    height=peer_fov_from_world_v336(w,learner_device='cpu')
    torch.testing.assert_close(height[0,0,:3],torch.ones(3))
