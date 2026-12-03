"""V240 final science scenario: scenario data, CPU/Warp reset, PHY, target legal and selective reset."""
from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pytest
import warp as wp
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.environment.rect_geometry_v234 import contains_building_xy,rect_point_distance
from zhang_xue.communication.common import is_in_blackout
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np

ROOT=Path(__file__).resolve().parents[1]
YAML=ROOT/'research/zhang_xue/configs/scenario_v240_final_scene_e2e_audit.yaml'
PRIOR=ROOT/'research/zhang_xue/configs/scenario_v235_rect_building_blackout_60_110m.yaml'


def validate_layout(w):
    E=w.envs
    buildings=w.build_wp.numpy().reshape(E,15,4).astype(np.float64)
    blackout=w.blackout_wp.numpy().reshape(E,7,3)
    pos=w.buffers['positions'].numpy().astype(np.float64)
    legal=w.buffers['target_legal_mask'].numpy()
    truth=w.buffers['truth'].numpy()
    assert not np.any(w.buffers['failed'].numpy())
    assert not np.any(w.buffers['geometry_error'].numpy())
    assert (truth.sum(axis=1)==30).all()
    for e in range(E):
        np.testing.assert_array_equal(pos[e,6],[0,0,0])
        assert np.max(np.linalg.norm(pos[e,:6,:2],axis=1))<=150.000001
        assert (pos[e,:6,2]==50).all()
        pair=[np.linalg.norm(pos[e,i,:2]-pos[e,j,:2]) for i in range(6) for j in range(i)]
        assert min(pair)>50.0
        for b in buildings[e]:
            assert rect_point_distance(0.0,0.0,b)>=160.-1.e-4
            assert 70<=2*b[2]<=120
            assert 80<=-2*b[3]<=140
            assert b[0]-b[2]>=10 and b[0]+b[2]<=990
            assert b[1]+b[3]>=10 and b[1]-b[3]<=990
            for xy in pos[e,:6,:2]:
                assert rect_point_distance(*xy,b)>=70.-1.e-4
        for j in range(15):
            for k in range(j):
                b1=buildings[e,j];b2=buildings[e,k]
                assert abs(b1[0]-b2[0])>=b1[2]+b2[2]+20.-1.e-4 or abs(b1[1]-b2[1])>=-b1[3]-b2[3]+20.-1.e-4
        for j,(ix,iy,r) in enumerate(blackout[e]):
            x=(ix+.5)*50.;y=(iy+.5)*50.
            assert 100<=r<=140
            assert math.hypot(x,y)>=r+155.-1.e-4
            for k in range(j):
                ox=(blackout[e,k,0]+.5)*50.; oy=(blackout[e,k,1]+.5)*50.;orr=blackout[e,k,2]
                assert math.hypot(x-ox,y-oy)>=r+orr-1.e-4
            for xy in pos[e,:6,:2]:
                assert math.hypot(x-xy[0],y-xy[1])>r
        for cid in range(400):
            x=(cid%20+.5)*50.;y=(cid//20+.5)*50.
            expect=math.hypot(x,y)>=201 and not any(contains_building_xy(x,y,b) for b in buildings[e])
            assert bool(legal[e,cid])==expect, (e,cid)
        assert np.all(truth[e,legal[e]==0]==0)
        assert int(legal[e].sum())>=30
    return buildings,blackout,pos


def test_v240_flags_require_exact_contract_and_v235_is_unchanged():
    c=load_scenario(YAML);old=load_scenario(PRIOR)
    assert (c.scene_v240,c.num_buildings,c.num_blackouts,c.num_targets,c.launch_radius_m,c.gcs_target_exclusion_m)==(True,15,7,30,150.,201.)
    assert (c.blackout_radius_min_m,c.blackout_radius_max_m,c.obstacle_shape,c.blackout_shape)==(100,140,'rectangle','circle_m')
    assert old.scene_v240 is False and old.num_targets==25 and old.launch_radius_m==200.0
    assert GPUWorldV80Params.from_yaml(YAML,envs=2,device='cpu').scene_v240
    assert not GPUWorldV80Params.from_yaml(PRIOR,envs=2,device='cpu').scene_v240
    with pytest.raises(ValueError):
        load_scenario(YAML,('gcs_target_exclusion_m=150.0',))
    with pytest.raises(ValueError):
        load_scenario(YAML,('num_blackouts=8',))


def test_warp_real_reset_128_worlds_and_phy_numeric_parity():
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(YAML,envs=128,device='cpu',seed=44))
    bs,bo,pos=validate_layout(w)
    gain=w.network.data['gain'].numpy()
    for e in range(128):
        ref=compute_channel_gain_v67_np(pos[e:e+1].astype(np.float32),bs[e].astype(np.float32),bo[e],3,20,50,
                obstacle_model='multi_obstacle',per_building_loss_db=12.,blackout_shape='circle_m')
        np.testing.assert_allclose(ref[0],gain[e],rtol=.005,atol=1.e-14)


def test_selective_gpu_reset_does_not_change_other_worlds():
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(YAML,envs=4,device='cpu',seed=44))
    b0=w.build_wp.numpy().copy(); z0=w.blackout_wp.numpy().copy();p0=w.buffers['positions'].numpy().copy()
    done=np.array([0,1,0,1],np.uint8)
    w.reset(done=done)
    b1=w.build_wp.numpy(); z1=w.blackout_wp.numpy();p1=w.buffers['positions'].numpy()
    np.testing.assert_array_equal(b1[:15],b0[:15]);np.testing.assert_array_equal(b1[30:45],b0[30:45])
    np.testing.assert_array_equal(z1[:7],z0[:7]);np.testing.assert_array_equal(z1[14:21],z0[14:21])
    np.testing.assert_array_equal(p1[0],p0[0]);np.testing.assert_array_equal(p1[2],p0[2])
    assert not np.array_equal(b1[15:30],b0[15:30]);assert not np.array_equal(z1[7:14],z0[7:14])
    validate_layout(w)
    actions=wp.array(np.zeros((4,6,2),np.float32),device='cpu',dtype=wp.float32)
    discrete=wp.array(np.ones((4,6),np.int32),device='cpu',dtype=wp.int32)
    w.step(actions,discrete)
    assert np.isfinite(w.buffers['reward'].numpy()).all()
    assert np.isfinite(w.buffers['obs'].numpy()).all()
    assert not w.buffers['failed'].numpy().any()
    assert not w.network.data['overflow'].numpy().any()


def test_cpu_reference_resets_50_episodes_all_targets_outside_201m():
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    c=load_scenario(YAML)
    env=ZhangXue7NodePacketEnv(c,seed=44)
    for ep in range(50):
        env.reset()
        assert len(env.buildings)==15 and len(env.blackout_centers)==7
        assert env.true_targets.sum()==30
        assert np.linalg.norm(env.positions[:6,:2],axis=1).max()<=150.
        for b in env.buildings:
            assert rect_point_distance(0.,0.,b)>=160.-1.e-4
        for cid in np.flatnonzero(env.true_targets):
            x=(cid%20+.5)*50.;y=(cid//20+.5)*50.
            assert math.hypot(x,y)>=201.0
            assert all(not contains_building_xy(x,y,b) for b in env.buildings)
        for j,(ix,iy,r) in enumerate(env.blackout_centers):
            assert 100<=r<=140
            x=(ix+.5)*50.;y=(iy+.5)*50.
            assert math.hypot(x,y)>=r+155.
            for k in range(j):
                ox=(env.blackout_centers[k][0]+.5)*50.;oy=(env.blackout_centers[k][1]+.5)*50.
                assert math.hypot(x-ox,y-oy)>=r+env.blackout_centers[k][2]


def test_episode_coverage_metrics_accept_per_world_boolean_legal_masks():
    # Regression: completed episode used to crash on the bool -> intp cast.
    from scripts.gpu.episode_metrics_v87 import coverage_percentages
    own=np.array([[1,1,0,1],[0,1,1,0]],dtype=np.uint8)
    gcs=np.array([[1,0,0,0],[0,0,1,0]],dtype=np.uint8)
    legal=np.array([[True,False,True,False],[False,True,True,False]],dtype=np.bool_)
    result=coverage_percentages(own,gcs,legal)
    np.testing.assert_allclose(result['team_coverage_legal_pct'],[50.,100.])
    np.testing.assert_allclose(result['gcs_delivered_coverage_legal_pct'],[50.,50.])
    old=coverage_percentages(own,gcs,np.array([0,2],dtype=np.int32))
    np.testing.assert_allclose(old['team_coverage_legal_pct'],[50.,50.])
    with pytest.raises(ValueError,match='integer'):
        coverage_percentages(own,gcs,np.array([0.,2.]))
