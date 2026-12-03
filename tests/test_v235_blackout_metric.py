"""V235 opt-in blackout radii in meters; V234 legacy circle radii in cells."""
from __future__ import annotations
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
import pytest
import warp as wp
from zhang_xue.communication.common import is_in_blackout
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67,compute_channel_gain_v67_np
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.environment.random_scene_v230 import generate_scene,sample_launch_sector

ROOT=Path(__file__).resolve().parents[1]
V235=ROOT/'research/zhang_xue/configs/scenario_v235_rect_building_blackout_60_110m.yaml'
V234=ROOT/'research/zhang_xue/configs/scenario_v234_rect_building_circle_blackout.yaml'
PLOT=ROOT/'docs/v235_blackout_60_110m/actual_warp_reset_v235_seed44.json'


def test_v235_config_and_legacy_mode_untouched():
    a=load_scenario(V235);b=load_scenario(V234)
    assert (a.blackout_shape,a.blackout_radius_min_m,a.blackout_radius_max_m)==('circle_m',60,110)
    assert (a.obstacle_shape,a.num_buildings,a.num_blackouts,a.num_targets)==('rectangle',10,5,25)
    assert (a.gcs_x_m,a.gcs_y_m,a.gcs_z_m)==(0,0,0)
    assert (b.blackout_shape,b.obstacle_shape)==('circle','rectangle')
    assert GPUWorldV80Params.from_yaml(V235,envs=8,device='cpu').blackout_shape_id==2
    assert GPUWorldV80Params.from_yaml(V234,envs=8,device='cpu').blackout_shape_id==1
    for lo,hi in [(120,110),(0,110),(60,501)]:
        with pytest.raises(ValueError):replace(a,blackout_radius_min_m=lo,blackout_radius_max_m=hi)
    with pytest.raises(ValueError):replace(a,randomize_geometry=False)


def test_metric_radius_not_grid_cell_radius_at_boundary():
    regions=[(10,10,80)]
    # Center (525,525) metres. The 80m radius is NOT 80*50m.
    assert is_in_blackout((604.,525.,50.),regions,shape='circle_m')
    assert is_in_blackout((605.,525.,50.),regions,shape='circle_m')
    assert not is_in_blackout((606.,525.,50.),regions,shape='circle_m')
    assert is_in_blackout((606.,525.,50.),[(10,10,2)],shape='circle')  # legacy 100m
    assert not is_in_blackout((626.,525.,50.),[(10,10,2)],shape='circle')


def test_numpy_vs_actual_warp_link_loss_with_metric_circle_boundary():
    p=np.array([[[604.,525.,50.],[606.,525.,50.],[705.,525.,0.]]],dtype=np.float32)
    regions=np.array([[10,10,80]],dtype=np.int32)
    ref=compute_channel_gain_v67_np(p,np.empty((0,4),np.float32),regions,3,20,50,
                   obstacle_model='multi_obstacle',blackout_shape='circle_m')
    assert np.all(ref[0,0]==0.)
    assert ref[0,1,2]>0.
    W=wp.array(p,dtype=wp.float32,device='cpu')
    A=wp.array(np.ones((1,3),np.uint8),dtype=wp.uint8,device='cpu')
    B=wp.array(np.empty((0,4),np.float32),dtype=wp.float32,device='cpu')
    R=wp.array(regions,dtype=wp.int32,device='cpu')
    G=wp.zeros((1,3,3),dtype=wp.float32,device='cpu')
    wp.launch(compute_channel_gain_v67,dim=(1,3),inputs=[W,A,B,R,G,3,0,1,3,20,50.,1,12.,0,1,2],device='cpu')
    np.testing.assert_allclose(G.numpy(),ref,rtol=.003,atol=1e-14)


def test_v235_warp_16_world_reset_exact_geometry_and_network():
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(V235,envs=16,device='cpu',seed=44))
    assert not w.buffers['failed'].numpy().any()
    b=w.build_wp.numpy().reshape(16,10,4)
    bo=w.blackout_wp.numpy().reshape(16,5,3)
    poses=w.buffers['positions'].numpy()
    assert np.all((bo[:,:,2]>=60)&(bo[:,:,2]<=110))
    assert np.all(b[:,:,3]<0)
    assert np.all(w.buffers['truth'].numpy().sum(axis=1)==25)
    assert np.all(poses[:,6]==0)
    assert np.all(poses[:,:6,2]==50)
    assert np.all(np.linalg.norm(poses[:,:6,:2].astype('float64'),axis=2)<=200)
    for e in range(16):
        for j in range(5):
            cx=(bo[e,j,0]+.5)*50.;cy=(bo[e,j,1]+.5)*50.;radius=bo[e,j,2]
            for i in range(6):
                assert (poses[e,i,0]-cx)**2+(poses[e,i,1]-cy)**2>radius**2
        np_gain=compute_channel_gain_v67_np(poses[e:e+1],b[e],bo[e],3,20,50,
                          obstacle_model='multi_obstacle',per_building_loss_db=12,blackout_shape='circle_m')
        np.testing.assert_allclose(np_gain[0],w.network.data['gain'].numpy()[e],rtol=.005,atol=1e-14)
    before=w.blackout_wp.numpy().copy()
    w.reset(done=np.array([0]*8+[1]*8,np.uint8))
    np.testing.assert_array_equal(w.blackout_wp.numpy()[:40],before[:40])
    assert not np.array_equal(w.blackout_wp.numpy()[40:],before[40:])
    acts=wp.array(np.zeros((16,6,2),np.float32),dtype=wp.float32,device='cpu')
    dst=wp.array(np.zeros((16,6),np.int32),dtype=wp.int32,device='cpu')
    w.step(acts,dst)
    assert not w.buffers['failed'].numpy().any()


def test_cpu_scene_random_metric_blackouts_valid():
    rng=np.random.default_rng(44)
    for _ in range(100):
        spawns=sample_launch_sector(rng)
        buildings,bo,r=generate_scene(rng,10,5,randomize_sizes=True,
               blackout_shape='circle_m',spawn_xy=spawns,obstacle_shape='rectangle',
               blackout_radius_min_m=60,blackout_radius_max_m=110)
        assert len(buildings)==10 and len(bo)==5
        assert all(60<=radius<=110 for _,_,radius in bo)
        for px,py in spawns:
            assert not is_in_blackout((px,py,50),bo,shape='circle_m')


def test_two_real_warp_reset_plots_are_grounded():
    d=json.loads(PLOT.read_text())
    assert d['seed']==44 and len(d['episode_snapshots'])==2
    for e in d['episode_snapshots']:
        assert len(e['blackout_regions'])==5
        assert len(e['building_footprints'])==10
        assert len(e['target_cells'])==25
        assert all(60<=r['radius_m']<=110 for r in e['blackout_regions'])
        assert e['gcs_position']==[0,0,0]
    assert d['episode_snapshots'][0]['blackout_regions']!=d['episode_snapshots'][1]['blackout_regions']
