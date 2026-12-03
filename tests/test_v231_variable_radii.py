"""V231 variable radii, frozen V230/V157 parity, and per-world Warp CPU geometry gates."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
V231=ROOT/'research/zhang_xue/configs/scenario_v231_random_building_blackout_radii.yaml'
V231_MAN=ROOT/'research/zhang_xue/configs/scenario_v231_manhattan_comparison.yaml'
V230=ROOT/'research/zhang_xue/configs/scenario_v230_random_25targets_10buildings_5blackouts.yaml'
V157=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'


def validate_geometry(buildings,blackouts,truth,legal,positions):
    b=np.asarray(buildings)
    bo=np.asarray(blackouts)
    assert b.shape==(10,4) and bo.shape==(5,3)
    assert (b[:,3]==75).all() and ((b[:,2]>=30)&(b[:,2]<=60)).all()
    assert ((bo[:,2]>=2)&(bo[:,2]<=4)).all()
    assert len(set(map(tuple,bo[:,:2])))==5
    for i, (bx,by,r,h) in enumerate(b):
        assert bx-r>=10 and bx+r<=990 and by-r>=10 and by+r<=990
        for sx,sy in positions[:6,:2]:
            assert np.hypot(bx-sx,by-sy)>=r+70-1e-5
        for j in range(i):
            px,py,pr,_=b[j]
            assert np.hypot(bx-px,by-py)>=max(120,r+pr+50)-1e-5
    for cx,cy,r in bo:
        assert 3<=cx<=16 and 3<=cy<=16
        for sx,sy in positions[:6,:2]:
            assert (sx-(cx+.5)*50)**2 + (sy-(cy+.5)*50)**2 > (r*50)**2
    assert np.asarray(truth).sum()==25
    assert np.asarray(legal).shape==(400,)
    for cid in range(400):
        x=(cid%20+.5)*50;y=(cid//20+.5)*50
        valid=all((x-bx)**2+(y-by)**2>r*r for bx,by,r,h in b)
        assert bool(legal[cid])==valid
    assert np.all(np.asarray(truth)[np.logical_not(legal)]==0)
    np.testing.assert_array_equal(positions[6],[0,0,0])


def test_v231_opt_in_and_old_versions_unmodified():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    c=load_scenario(V231)
    assert c.randomize_geometry and c.randomize_sizes and c.blackout_shape == "circle"
    assert load_scenario(V231_MAN).blackout_shape == "manhattan"
    assert (c.num_targets,c.num_buildings,c.num_blackouts,c.pd,c.pf)==(25,10,5,.9,.1)
    assert (c.gcs_x_m,c.gcs_y_m,c.gcs_z_m)==(0,0,0)
    assert not load_scenario(V230).randomize_sizes
    assert not load_scenario(V157).randomize_sizes
    assert GPUWorldV80Params.from_yaml(V231,envs=2,device='cpu').randomize_sizes
    assert GPUWorldV80Params.from_yaml(V231,envs=2,device='cpu').blackout_shape_id==1
    assert GPUWorldV80Params.from_yaml(V231_MAN,envs=2,device='cpu').blackout_shape_id==0
    assert not GPUWorldV80Params.from_yaml(V230,envs=2,device='cpu').randomize_sizes


def test_cpu_generator_reproducible_and_diverse():
    from zhang_xue.environment.random_scene_v230 import generate_scene,SPAWNS_XY
    spawn=np.array([(x,y,50) for x,y in SPAWNS_XY]+[(0,0,0)])
    all_r=set();all_bo_r=set()
    for seed in range(500):
        a=generate_scene(np.random.default_rng(seed),randomize_sizes=True,blackout_shape="circle")
        b=generate_scene(np.random.default_rng(seed),randomize_sizes=True,blackout_shape="circle")
        assert a==b
        buildings,blackouts,_=a
        all_r.update(int(v[2]) for v in buildings)
        all_bo_r.update(int(v[2]) for v in blackouts)
        # Physical/sensor invariants without targets, checked in Warp test with truth.
        for i,(bx,by,r,h) in enumerate(buildings):
            assert h==75 and 30<=r<=60
            assert all((bx-sx)**2+(by-sy)**2 >= (r+70)**2 for sx,sy in SPAWNS_XY)
            for j in range(i):
                x,y,rprev,_=buildings[j]
                assert (bx-x)**2+(by-y)**2 >= max(120,r+rprev+50)**2
        for cx,cy,rad in blackouts:
            assert 2<=rad<=4
            assert all((sx-(cx+.5)*50)**2 + (sy-(cy+.5)*50)**2>(rad*50)**2
                       for sx,sy in SPAWNS_XY)
    assert all_r==set(range(30,61)) and all_bo_r=={2,3,4}


def test_cpu_environment_per_region_radii_change_and_network_visibility():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    from zhang_xue.communication.common import is_in_blackout
    env=ZhangXue7NodePacketEnv(load_scenario(V231),seed=44)
    env.reset()
    b0=tuple(env.buildings);bo0=tuple(env.blackout_centers)
    assert len(bo0)==5 and all(len(z)==3 for z in bo0)
    assert env.net.blackout_centers==list(bo0)
    # A point at Euclidean distance r*50 from the center is inside;
    # next position just outside that circle isn't. This is actual XY geometry.
    for cx,cy,r in bo0:
        p=[(cx+r+0.5)*50,(cy+0.5)*50,50]
        q=[(cx+r+1.5)*50,(cy+0.5)*50,50]
        assert is_in_blackout(p,[(cx,cy,r)],manhattan_r=99,shape="circle")
        assert not is_in_blackout(q,[(cx,cy,r)],manhattan_r=99,shape="circle")
    env.reset()
    assert tuple(env.buildings)!=b0 and tuple(env.blackout_centers)!=bo0
    assert env.true_targets.sum()==25


def test_warp_two_worlds_random_radii_phy_and_selective_reset():
    import warp as wp
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(V231,envs=2,device='cpu',seed=44))
    b=w.build_wp.numpy().copy();z=w.blackout_wp.numpy().copy();pos=w.buffers['positions'].numpy().copy()
    truths=w.buffers['truth'].numpy().copy();legal=w.buffers['target_legal_mask'].numpy().copy()
    for e in range(2):
        validate_geometry(b[e*10:(e+1)*10],z[e*5:(e+1)*5],truths[e],legal[e],pos[e])
        ref=compute_channel_gain_v67_np(pos[e:e+1],b[e*10:(e+1)*10],z[e*5:(e+1)*5],3,20,50,
                       obstacle_model='multi_obstacle',per_building_loss_db=12,blackout_shape='circle')
        np.testing.assert_allclose(w.network.data['gain'].numpy()[e],ref[0],rtol=.005,atol=1e-14)
    assert not np.array_equal(b[:10],b[10:])
    w.reset(done=np.array([0,1],dtype=np.uint8))
    np.testing.assert_array_equal(w.build_wp.numpy()[:10],b[:10])
    np.testing.assert_array_equal(w.blackout_wp.numpy()[:5],z[:5])
    np.testing.assert_array_equal(w.buffers['truth'].numpy()[0],truths[0])
    assert not np.array_equal(w.build_wp.numpy()[10:],b[10:])
    assert not np.array_equal(w.blackout_wp.numpy()[5:],z[5:])
    c=wp.array(np.zeros((2,6,2),dtype=np.float32),dtype=wp.float32,device='cpu')
    d=wp.array(np.zeros((2,6),dtype=np.int32),dtype=wp.int32,device='cpu')
    w.step(c,d)
    assert np.all(w.buffers['truth'].numpy().sum(1)==25)
    assert not w.buffers['failed'].numpy().any()


def test_legacy_v230_fixed_radii_and_legacy_v157():
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    for yaml, count,expected_height in ((V230,25,False),(V157,15,False)):
        w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(yaml,envs=2,device='cpu',seed=44))
        b=w.build_wp.numpy(); z=w.blackout_wp.numpy()
        assert np.all(b[:,2]==45)
        assert not w.params.randomize_sizes
        if yaml==V230:
            assert z.shape==(10,3) and np.all(z[:,2]==3)
            assert np.all((b[:,3]>=70)&(b[:,3]<=80))
        else:
            assert z.shape==(2,2) and w.blackout_r==3
        assert np.all(w.buffers['truth'].numpy().sum(1)==count)


def test_blackout_each_region_radius_controls_actual_warp_radio_and_obs():
    """Nontrivial radius threshold: exact same cell changes status from r2 to r3."""
    import warp as wp
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(V231_MAN,envs=1,device='cpu',seed=44))
    regions=w.blackout_wp.numpy()
    regions[:]=[19,19,2]
    regions[0]=[10,10,2]
    wp.copy(w.blackout_wp,wp.array(regions,dtype=wp.int32,device='cpu'))
    p=w.buffers['positions'].numpy()
    p[0,0,:]=[(13.5)*50,(10.5)*50,50]  # Manhattan 3 from center(10,10)
    wp.copy(w.buffers['positions'],wp.array(p,dtype=wp.float32,device='cpu'))
    w._update_phy();w._observe()
    assert w.buffers['obs'].numpy()[0,0,5]==1
    assert w.network.data['gain'].numpy()[0,0,6]>0
    regions[0]=[10,10,3]
    wp.copy(w.blackout_wp,wp.array(regions,dtype=wp.int32,device='cpu'))
    w._update_phy();w._observe()
    assert w.buffers['obs'].numpy()[0,0,5]==0
    assert (w.network.data['gain'].numpy()[0,0]==0).all()


def test_building_heights_above_all_agents_have_equivalent_ray_occlusion():
    """No vertical UAV control: endpoints z in [0,50], heights 70/80 clip nothing."""
    from zhang_xue.communication.common import segment_hits_cylinder_3d_fp32
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np
    base=np.array([(280,280,45,75),(520,320,60,75),(480,560,30,75)],dtype=np.float32)
    b70=base.copy();b70[:,3]=70
    b80=base.copy();b80[:,3]=80
    p=np.array([[[90,110,50],[210,140,50],[330,110,50],[450,140,50],
                 [570,110,50],[690,140,50],[0,0,0]]],dtype=np.float32)
    args=(np.array([[15,5],[14,15]],dtype=np.int32),3,20,50)
    g70=compute_channel_gain_v67_np(p,b70,*args,obstacle_model='multi_obstacle')
    g80=compute_channel_gain_v67_np(p,b80,*args,obstacle_model='multi_obstacle')
    np.testing.assert_array_equal(g70,g80)
    for start in ((0,0,50),(500,500,50),(1000,1000,50)):
        for end in ((280,280,0),(500,500,0),(800,200,0)):
            for x,y,r,_ in base:
                assert segment_hits_cylinder_3d_fp32(start,end,float(x),float(y),float(r),70.0)==segment_hits_cylinder_3d_fp32(start,end,float(x),float(y),float(r),80.0)


def test_circle_vs_manhattan_differ_in_physics_not_just_plot():
    from zhang_xue.communication.common import is_in_blackout
    # Both rules share the SAME center (10,10), radius 3 cells.
    centers=[(10,10,3)]
    center=(525.0,525.0)
    # Offset (2,2) cells: within Euclidean radius 3 but outside Manhattan radius 3.
    diagonal=[center[0]+100.0,center[1]+100.0,50]
    assert is_in_blackout(diagonal,centers,shape='circle')
    assert not is_in_blackout(diagonal,centers,shape='manhattan')
    # Continuous XY test: even though still in grid cell +3 on X,
    # a point 160m away lies beyond the 150m Euclidean disk boundary.
    fringe=[center[0]+160,center[1],50]
    assert not is_in_blackout(fringe,centers,shape='circle')
    assert is_in_blackout(fringe,centers,shape='manhattan')
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np
    positions=np.array([[diagonal,[0.,0.,0.]]],dtype=np.float32)
    b=np.empty((0,4),dtype=np.float32)
    bo=np.array(centers,dtype=np.int32)
    circ=compute_channel_gain_v67_np(positions,b,bo,3,20,50,blackout_shape='circle')
    grid=compute_channel_gain_v67_np(positions,b,bo,3,20,50,blackout_shape='manhattan')
    assert circ[0,0,1]==0
    assert grid[0,0,1]>0
    for bad in ('disk','euclidean','CIRCLE',None):
        with pytest.raises(ValueError):
            is_in_blackout(diagonal,centers,shape=bad)


def test_two_yaml_modes_warp_radio_and_obs_match_numpy():
    import warp as wp
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np
    for path,mode in ((V231,'circle'),(V231_MAN,'manhattan')):
        c=load_scenario(path)
        assert c.blackout_shape==mode
        world=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(path,envs=2,device='cpu',seed=44))
        buildings=world.build_wp.numpy()
        blackouts=world.blackout_wp.numpy()
        poses=world.buffers['positions'].numpy()
        assert len(np.flatnonzero(world.buffers['truth'].numpy()[0])) == 25
        for e in range(2):
            bo=blackouts[e*5:e*5+5]
            assert len({(int(v[0]),int(v[1])) for v in bo})==5
            for u in range(6):
                from zhang_xue.communication.common import is_in_blackout
                assert not is_in_blackout(poses[e,u],bo,shape=mode)
            ref=compute_channel_gain_v67_np(poses[e:e+1], buildings[e*10:e*10+10],bo,3,20,50,
                    obstacle_model='multi_obstacle',per_building_loss_db=12,blackout_shape=mode)
            np.testing.assert_allclose(world.network.data['gain'].numpy()[e],ref[0],rtol=.005,atol=1e-14)
        # Deliberate same geometry + positions probe differentiates both modes.
        regions=world.blackout_wp.numpy()
        for e in range(2):
            regions[e*5:e*5+5]=[19,19,2]
            regions[e*5]=[10,10,3]
        wp.copy(world.blackout_wp,wp.array(regions,dtype=wp.int32,device='cpu'))
        positions=world.buffers['positions'].numpy()
        positions[:,0,:]=[625.0,625.0,50.0]
        wp.copy(world.buffers['positions'],wp.array(positions,dtype=wp.float32,device='cpu'))
        world._update_phy();world._observe()
        expected=0.0 if mode=='circle' else 1.0
        for e in range(2):
            assert world.buffers['obs'].numpy()[e,0,5]==expected
            assert (world.network.data['gain'].numpy()[e,0,6]==0)==(mode=='circle')


def test_yaml_invalid_mode_fails_closed():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.configuration import EnvConfigV54
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    base=load_scenario(V231)
    with pytest.raises(ValueError):
        EnvConfigV54(**{**vars(base),'blackout_shape':'ellipse'})
    with pytest.raises(ValueError):
        GPUWorldV80Params.from_yaml(V157,envs=1,device='cpu',blackout_shape_id=1)


def test_cpu_full_network_channel_switches_with_shape_without_rendering():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    env=ZhangXue7NodePacketEnv(load_scenario(V231),seed=44)
    env.reset()
    net=env.net
    assert net.blackout_shape=='circle'
    positions=env.positions.copy()
    positions[0]=[625.,625.,50.] # (2,2) cells from (10,10), circular radius 3 inside
    net.blackout_centers=[(10,10,3)]
    net.buildings=[] # isolate blackout from building NLoS
    net.update_positions(positions)
    assert net.chan_gain[0,6]==0.0
    net.blackout_shape='manhattan'
    net.update_channel_matrix()
    assert net.chan_gain[0,6]>0.0
    # Restore configuration to test reset restores correct mode and geometry.
    env.reset()
    assert net.blackout_shape=='circle'
    assert len(net.blackout_centers)==5
