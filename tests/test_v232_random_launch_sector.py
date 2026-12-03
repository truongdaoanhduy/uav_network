"""V232 launch geometry: stochastic sector, 50 m collision separation, two-world reset."""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
V232=ROOT/'research/zhang_xue/configs/scenario_v232_random_gcs_quarter_disk_200m.yaml'
V231=ROOT/'research/zhang_xue/configs/scenario_v231_random_building_blackout_radii.yaml'
V157=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'


def _check_spawns(coords):
    poses=np.asarray(coords,dtype=np.float64)
    assert poses.shape==(6,2) and np.isfinite(poses).all()
    assert np.all(poses>=10.0) and np.all(poses<=990.0)
    assert np.all(np.linalg.norm(poses,axis=1)<=200.00002)
    distances=[np.linalg.norm(poses[i]-poses[j]) for i in range(6) for j in range(i)]
    assert len(distances)==15 and min(distances)>50.0


def _check_world(world,e):
    from zhang_xue.communication.common import is_in_blackout
    xy=world.buffers['positions'].numpy()[e,:6,:2]
    _check_spawns(xy)
    np.testing.assert_array_equal(world.buffers['positions'].numpy()[e,6],[0.,0.,0.])
    np.testing.assert_allclose(world.buffers['launch_xy'].numpy()[e],xy,rtol=0,atol=0)
    b=world.build_wp.numpy()[e*10:(e+1)*10]
    bo=world.blackout_wp.numpy()[e*5:(e+1)*5]
    for x,y,r,h in b:
        assert h==75 and 30<=r<=60
        assert min(np.linalg.norm(xy-(x,y),axis=1)) >= r + 70.0 - .00005
    for pt in xy:
        assert not is_in_blackout(pt,bo,shape='circle')
    assert world.buffers['truth'].numpy()[e].sum()==25
    assert world.buffers['geometry_error'].numpy()[e]==0
    assert world.buffers['failed'].numpy()[e]==0


def test_legacy_configs_stay_fixed_and_v232_is_opt_in():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    c=load_scenario(V232)
    assert (c.uav_initialization,c.launch_radius_m,c.uav_safe_distance_m)==('gcs_quarter_disk',200.,50.)
    assert c.randomize_geometry and c.num_targets==25 and c.blackout_shape=='circle'
    assert load_scenario(V231).uav_initialization=='legacy_fixed'
    assert load_scenario(V157).uav_initialization=='legacy_fixed'
    assert GPUWorldV80Params.from_yaml(V232,envs=2,device='cpu').uav_initialization_id==1
    assert GPUWorldV80Params.from_yaml(V231,envs=2,device='cpu').uav_initialization_id==0


def test_cpu_seeded_random_launch_1000_seeds_and_rerolls():
    from zhang_xue.environment.random_scene_v230 import sample_launch_sector
    seen=set()
    for seed in range(1000):
        a=sample_launch_sector(np.random.default_rng(seed))
        b=sample_launch_sector(np.random.default_rng(seed))
        np.testing.assert_array_equal(a,b)
        _check_spawns(a)
        seen.add(tuple(a.ravel()))
    assert len(seen)==1000
    with pytest.raises(ValueError,match='V232'):
        sample_launch_sector(np.random.default_rng(44),min_separation_m=141.4)


def test_actual_cpu_environment_seeded_episode_resets_and_geometry():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    from zhang_xue.communication.common import is_in_blackout
    cfg=load_scenario(V232)
    env=ZhangXue7NodePacketEnv(cfg,seed=44)
    prev=[]
    for step in range(64):
        env.reset()
        coords=env.positions[:6,:2].copy()
        _check_spawns(coords)
        np.testing.assert_array_equal(env.positions[6],[0.,0.,0.])
        assert env.true_targets.sum()==25
        for x,y,r,h in env.buildings:
            assert min(np.linalg.norm(coords-(x,y),axis=1)) >= r+70-1e-5
        for p in coords:
            assert not is_in_blackout(p,env.blackout_centers,shape=cfg.blackout_shape)
        prev.append(tuple(coords.ravel()))
    assert len(set(prev))==64


def test_warp_cpu_32_worlds_reset_selective_and_step():
    import warp as wp
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(V232,envs=32,device='cpu',seed=44))
    for e in range(32):
        _check_world(w,e)
    prev=w.buffers['positions'].numpy().copy()
    prev_b=w.build_wp.numpy().copy()
    prev_z=w.blackout_wp.numpy().copy()
    m=np.zeros(32,dtype=np.uint8);m[1::2]=1
    w.reset(done=m)
    xy=w.buffers['positions'].numpy()
    b=w.build_wp.numpy();bo=w.blackout_wp.numpy()
    for e in range(32):
        _check_world(w,e)
        if e%2==0:
            np.testing.assert_array_equal(xy[e],prev[e])
            np.testing.assert_array_equal(b[e*10:(e+1)*10],prev_b[e*10:(e+1)*10])
            np.testing.assert_array_equal(bo[e*5:(e+1)*5],prev_z[e*5:(e+1)*5])
        else:
            assert not np.array_equal(xy[e,:6,:2],prev[e,:6,:2])
            assert not np.array_equal(b[e*10:(e+1)*10],prev_b[e*10:(e+1)*10])
    continuous=wp.array(np.zeros((32,6,2),np.float32),dtype=wp.float32,device='cpu')
    discrete=wp.array(np.zeros((32,6),np.int32),dtype=wp.int32,device='cpu')
    w.step(continuous,discrete)
    assert not w.buffers['failed'].numpy().any()
    assert np.isfinite(w.buffers['reward'].numpy()).all()


def test_million_sampling_evidence_file():
    report=ROOT/'docs/v232_gcs_launch/launch_1048576_montecarlo.json'
    data=json.loads(report.read_text())
    assert data['sampled_episodes']>1_000_000
    assert data['accepted_pairwise_comparisons']==15*data['sampled_episodes']
    assert data['collision_or_boundary_violations']==0
    assert data['placement_failures']==0
    assert data['rejected_close_uav_proposals']>0
    assert data['max_proposals_for_one_uav']<4096
    assert data['minimum_accepted_pair_distance_m']>50.0


def test_actual_warp_million_scene_stress_report():
    report=ROOT/'docs/v232_gcs_launch/warp_cpu_scene_1048576_stress.json'
    d=json.loads(report.read_text())
    assert d['sampled_warp_cpu_scene_resets']>1_000_000
    assert not any(d[k] for k in ('bad_spawns','unplaceable_scene_worlds',
                                  'buildings_overlapping_spawn','blackouts_covering_spawn'))
    assert d['min_accepted_pair_m']>50.0
    assert d['repeated_full_six_uav_layouts']==0
    assert d['max_radius_m']<=200.0
    assert d['minimum_wall_coordinate_m']>=10.0


def test_invalid_v232_launch_configuration_rejected():
    from dataclasses import replace
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    valid=load_scenario(V232)
    for modifications in (
        {'launch_radius_m':250.0},
        {'uav_safe_distance_m':141.4},
        {'gcs_x_m':50.0},
        {'num_uavs':7},
        {'uav_initialization':'launch_disk'},
        {'randomize_geometry':False},
    ):
        with pytest.raises(ValueError):
            replace(valid,**modifications)
    params=GPUWorldV80Params.from_yaml(V232,envs=1,device='cpu')
    for changes in ({'launch_radius_m':250.0},{'uav_safe_distance_m':141.4},{'gcs_x_m':50.0}):
        with pytest.raises(ValueError):
            replace(params,**changes).validate()
