"""V234 rectangle/cuboid obstacles: physical geometry, sensing, PHY, reset and old-model gates."""
from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.kernels.rect_geometry_v234 import _segment_hits_rect_xy_v234,_segment_hits_rect3d_v234
from zhang_xue.gpu.kernels.mission_v79_kernels import _safe_xy_v79

@wp.kernel
def _probe_v234(b:wp.array2d(dtype=wp.float32),out:wp.array(dtype=wp.int32)):
    out[0]=_segment_hits_rect_xy_v234(420.,525.,590.,525.,500.,500.,60.,30.)
    out[1]=_segment_hits_rect_xy_v234(420.,550.,590.,550.,500.,500.,60.,30.)
    out[2]=_segment_hits_rect3d_v234(420.,525.,50.,590.,525.,0.,500.,500.,60.,30.)
    out[3]=_segment_hits_rect3d_v234(420.,525.,90.,590.,525.,90.,500.,500.,60.,30.)
    out[4]=_safe_xy_v79(430.,500.,15.,0.,b,1,5.,0)
    out[5]=_safe_xy_v79(420.,500.,0.,0.,b,1,5.,0)

ROOT=Path(__file__).resolve().parents[1]
V234=ROOT/'research/zhang_xue/configs/scenario_v234_rect_building_circle_blackout.yaml'
V233=ROOT/'research/zhang_xue/configs/scenario_v233_direct_xy_gcs_200m.yaml'
V157=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'


def test_config_opt_in_and_untouched_circular_scenarios():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    a=load_scenario(V234)
    assert (a.obstacle_shape,a.blackout_shape,a.randomize_geometry,a.num_targets)==('rectangle','circle',True,25)
    assert (a.num_buildings,a.num_blackouts,a.uav_initialization)==(10,5,'gcs_quarter_disk')
    assert GPUWorldV80Params.from_yaml(V234,envs=2,device='cpu').rectangular_buildings
    assert not GPUWorldV80Params.from_yaml(V233,envs=2,device='cpu').rectangular_buildings
    assert not GPUWorldV80Params.from_yaml(V157,envs=1,device='cpu').rectangular_buildings
    assert load_scenario(V233).obstacle_shape=='circle'


def test_axis_aligned_rect_geometry_differs_from_circle():
    from zhang_xue.environment.rect_geometry_v234 import contains_building_xy,segment_box_hit,rect_point_distance
    b=(500.,500.,60.,-30.)
    assert contains_building_xy(555.,525.,b)  # rectangle yes, corresponding circle no
    assert not ((555-500)**2+(525-500)**2 <= 60**2)
    assert not contains_building_xy(500.,555.,b) # corresponding circle yes, rectangle no
    assert ((500-500)**2+(555-500)**2 <=60**2)
    assert segment_box_hit((420,520,50),(580,520,0),b)
    assert not segment_box_hit((420,555,50),(580,555,0),b)
    assert segment_box_hit((420,533,50),(580,533,0),b,margin=4)
    assert not segment_box_hit((420,533,50),(580,533,0),b,margin=2)
    assert math.isclose(rect_point_distance(500,555,b),25)
    assert not segment_box_hit((420,520,90),(580,520,90),b)


def test_warp_cpu_rect_scene_constraints_target_mask_phy_parity():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np
    from zhang_xue.environment.rect_geometry_v234 import contains_building_xy,rect_point_distance
    from zhang_xue.communication.common import is_in_blackout
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(V234,envs=8,device='cpu',seed=44))
    bs=w.build_wp.numpy(); zs=w.blackout_wp.numpy(); poses=w.buffers['positions'].numpy()
    mask=w.buffers['target_legal_mask'].numpy()
    truth=w.buffers['truth'].numpy()
    for e in range(8):
        b=bs[e*10:(e+1)*10]; z=zs[e*5:(e+1)*5]
        assert b.shape==(10,4) and z.shape==(5,3)
        assert (b[:,3]<0).all()
        assert ((b[:,2]>=30)&(b[:,2]<=60)).all()
        assert ((-b[:,3]>=25)&(-b[:,3]<=55)).all()
        assert truth[e].sum()==25
        assert (poses[e,6]==0).all()
        assert (poses[e,:6,2]==50).all()
        assert (np.linalg.norm(poses[e,:6,:2].astype(np.float64),axis=1)<=200).all()
        for bi in b:
            x,y,hx,minus_hy=bi
            assert x-hx>=10 and x+hx<=990 and y+minus_hy>=10 and y-minus_hy<=990
            for pos in poses[e,:6,:2]:
                assert rect_point_distance(*pos,bi)>=70-1e-4
        for i in range(10):
            for j in range(i):
                xi,yi,hxi,negative_hyi=b[i]
                xj,yj,hxj,negative_hyj=b[j]
                assert abs(xi-xj)>=hxi+hxj+35-1e-5 or abs(yi-yj)>=(-negative_hyi-negative_hyj)+35-1e-5
        for c in range(400):
            cx=(c%20+.5)*50;cy=(c//20+.5)*50
            valid=all(not contains_building_xy(cx,cy,bi) for bi in b)
            assert bool(mask[e,c])==valid
        assert (truth[e][mask[e]==0]==0).all()
        for pt in poses[e,:6]:
            assert not is_in_blackout(pt,z,shape='circle')
        ref=compute_channel_gain_v67_np(poses[e:e+1],b,z,3,20,50,
                   obstacle_model='multi_obstacle',per_building_loss_db=12,blackout_shape='circle')
        np.testing.assert_allclose(ref[0],w.network.data['gain'].numpy()[e],rtol=.005,atol=1e-14)


def test_warp_reset_changes_rects_but_not_other_world_and_step_runs():
    import warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(V234,envs=2,device='cpu',seed=44))
    old=w.build_wp.numpy().copy();oldz=w.blackout_wp.numpy().copy();oldp=w.buffers['positions'].numpy().copy()
    w.reset(done=np.array([0,1],dtype=np.uint8))
    np.testing.assert_array_equal(w.build_wp.numpy()[:10],old[:10])
    np.testing.assert_array_equal(w.blackout_wp.numpy()[:5],oldz[:5])
    np.testing.assert_array_equal(w.buffers['positions'].numpy()[0],oldp[0])
    assert not np.array_equal(w.build_wp.numpy()[10:],old[10:])
    assert not np.array_equal(w.buffers['positions'].numpy()[1,:6],oldp[1,:6])
    ac=wp.array(np.zeros((2,6,2),np.float32),dtype=wp.float32,device='cpu')
    dest=wp.array(np.zeros((2,6),np.int32),dtype=wp.int32,device='cpu')
    w.step(ac,dest)
    assert not w.buffers['failed'].numpy().any()
    assert np.isfinite(w.buffers['reward'].numpy()).all()


def test_cpu_reference_environment_real_reset_and_sensing():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    from zhang_xue.environment.rect_geometry_v234 import contains_building_xy,rect_point_distance
    c=load_scenario(V234)
    env=ZhangXue7NodePacketEnv(c,seed=44)
    for i in range(25):
        env.reset()
        assert len(env.buildings)==10 and all(b[3]<0 for b in env.buildings)
        assert env.true_targets.sum()==25
        for b in env.buildings:
            for xy in env.positions[:6,:2]:
                assert rect_point_distance(*xy,b)>=70-1e-4
        for cid in np.flatnonzero(env.true_targets):
            x=(cid%20+.5)*50;y=(cid//20+.5)*50
            assert all(not contains_building_xy(x,y,b) for b in env.buildings)
        np.testing.assert_array_equal(env.positions[6],[0,0,0])


def test_warp_swept_segment_aabb_and_braking_shield():
    b=wp.array(np.array([[500.,500.,60.,-30.]],np.float32),dtype=wp.float32,device='cpu')
    out=wp.zeros(6,dtype=wp.int32,device='cpu')
    wp.launch(_probe_v234,dim=1,inputs=[b,out],device='cpu')
    assert out.numpy().tolist()==[1,0,1,0,0,1]


def test_rectangular_building_causes_link_loss_only_when_path_intersects():
    import warp as wp
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np,compute_channel_gain_v67
    # Same building: one path crosses the rectangular face, another grazes outside.
    b=np.array([[500.,500.,60.,-30.]],dtype=np.float32)
    p=np.array([[[420.,520.,50.],[580.,520.,50.],[420.,550.,50.],[580.,550.,50.]]],dtype=np.float32)
    bo=np.empty((0,2),dtype=np.int32)
    npref=compute_channel_gain_v67_np(p,b,bo,3,20,50,obstacle_model='multi_obstacle')
    # Same-length paths, but obstacle blocks only Y=520m line.
    assert npref[0,0,1] < npref[0,2,3] * .064
    assert npref[0,0,1] > npref[0,2,3] * .061
    alive=wp.array(np.ones((1,4),np.uint8),dtype=wp.uint8,device='cpu')
    wpos=wp.array(p,dtype=wp.float32,device='cpu')
    wb=wp.array(b,dtype=wp.float32,device='cpu')
    wbo=wp.array(np.empty((0,2),np.int32),dtype=wp.int32,device='cpu')
    gain=wp.zeros((1,4,4),dtype=wp.float32,device='cpu')
    wp.launch(compute_channel_gain_v67,dim=(1,4),inputs=[wpos,alive,wb,wbo,gain,4,1,0,3,20,50.,1,12.,0,0,0],device='cpu')
    np.testing.assert_allclose(gain.numpy(),npref,rtol=.003,atol=1e-14)


def test_tagged_rectangle_not_treated_as_negative_height_in_sensing():
    from zhang_xue.environment.rect_geometry_v234 import building_segment_hits
    b=(500.,500.,60.,-30.)
    assert building_segment_hits((420.,520.,50.),(580.,520.,0.),b)
    assert not building_segment_hits((420.,550.,50.),(580.,550.,0.),b)
    assert not building_segment_hits((420.,520.,90.),(580.,520.,90.),b)


def test_rect_config_requires_random_geometry():
    from dataclasses import replace
    from zhang_xue.configuration.loader import load_scenario
    c=load_scenario(V234)
    with pytest.raises(ValueError,match='randomize'):
        replace(c,randomize_geometry=False)
    with pytest.raises(ValueError,match='obstacle_shape'):
        replace(c,obstacle_shape='hexagon')
