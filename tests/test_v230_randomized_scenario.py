"""Focused, self-reviewed V230 scenario gates. Requires Warp CPU (not CUDA)."""
from __future__ import annotations
import numpy as np
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V230 = ROOT / 'research/zhang_xue/configs/scenario_v230_random_25targets_10buildings_5blackouts.yaml'
V157 = ROOT / 'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'


def _check_geometry(buildings, blackouts, truth, legal_mask, positions):
    b=np.asarray(buildings)
    assert b.shape == (10,4)
    assert np.all(b[:,2] == 45)
    assert np.all((b[:,3] >= 70) & (b[:,3] <= 80))
    assert len(set(map(tuple, b[:, :2]))) == 10
    for x,y,r,_ in b:
        assert 100.0 <= x <= 900.0 and 100.0 <= y <= 900.0
        for sx,sy in positions[:6,:2]:
            assert np.hypot(x-sx,y-sy) >= 115.0 - 1e-5
    for i in range(10):
        for j in range(i+1,10):
            assert np.linalg.norm(b[i,:2]-b[j,:2]) >= 120.0-1e-5
    assert len(blackouts)==5 and len(set(map(tuple,blackouts)))==5
    for cx,cy in np.asarray(blackouts)[:, :2]:
        assert 3 <= cx <= 16 and 3 <= cy <= 16
        for sx,sy in positions[:6,:2]:
            assert abs(cx-int(sx//50))+abs(cy-int(sy//50))>3
    assert int(np.asarray(truth).sum()) == 25
    legal=np.asarray(legal_mask,dtype=np.bool_)
    assert legal.shape==(400,)
    for cid in range(400):
        x=(cid%20+.5)*50.0;y=(cid//20+.5)*50.0
        expected=all((x-bx)**2+(y-by)**2>r*r for bx,by,r,h in b)
        assert bool(legal[cid])==expected
    assert not np.any(np.asarray(truth).astype(bool)&~legal)


def test_configuration_and_old_freeze():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    a=load_scenario(V230); old=load_scenario(V157)
    assert (a.num_targets,a.pd,a.pf,a.num_buildings,a.num_blackouts)==(25,.9,.1,10,5)
    assert a.randomize_geometry and (a.gcs_x_m,a.gcs_y_m,a.gcs_z_m)==(0,0,0)
    assert (old.num_targets,old.pd,old.pf,old.randomize_geometry)==(15,.85,.03,False)
    assert GPUWorldV80Params.from_yaml(V230, envs=2,device='cpu').num_targets==25
    assert GPUWorldV80Params.from_yaml(V157, envs=1,device='cpu').num_targets==15


def test_native_cpu_scenario_resets_randomize():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    env=ZhangXue7NodePacketEnv(load_scenario(V230),seed=44)
    env.reset()
    b0=list(env.buildings); bo0=list(env.blackout_centers)
    assert np.array_equal(env.positions[6],[0,0,0]); assert env.true_targets.sum()==25
    assert env.net.buildings==b0 and env.net.blackout_centers==bo0
    env.reset()
    assert env.true_targets.sum()==25 and np.array_equal(env.positions[6],[0,0,0])
    assert env.buildings!=b0 and env.blackout_centers!=bo0


def test_procedural_seed_repro_and_constraints():
    from zhang_xue.environment.random_scene_v230 import generate_scene,SPAWNS_XY
    for seed in range(120):
        x=generate_scene(np.random.default_rng(seed))
        y=generate_scene(np.random.default_rng(seed))
        assert x==y
        buildings, blackouts, _=x
        assert len(buildings)==10 and len(blackouts)==5
        for bx,by,br,bh in buildings:
            assert 70 <= bh <= 80 and br==45
            assert all((bx-sx)**2+(by-sy)**2>=115**2 for sx,sy in SPAWNS_XY)
    assert generate_scene(np.random.default_rng(44))!=generate_scene(np.random.default_rng(45))


def test_warp_cpu_world_per_env_selective_reset_step():
    import warp as wp
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    p=GPUWorldV80Params.from_yaml(V230, envs=2,device='cpu',seed=44)
    world=WarpParallelMissionV80(p)
    truth=world.buffers['truth'].numpy()
    pos=world.buffers['positions'].numpy()
    assert np.all(pos[:,6,:]==0)
    a=world.build_wp.numpy().copy();z=world.blackout_wp.numpy().copy()
    masks=world.buffers['target_legal_mask'].numpy()
    for e in (0,1):
        _check_geometry(a[e*10:e*10+10],z[e*5:e*5+5],truth[e],masks[e],pos[e])
    assert not np.array_equal(a[:10],a[10:])
    assert not np.array_equal(z[:5],z[5:])
    # Check self-contained PHY reference on both independent maps.
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np
    gain=world.network.data['gain'].numpy()
    for e in (0,1):
        expected=compute_channel_gain_v67_np(pos[e:e+1],a[e*10:e*10+10],z[e*5:e*5+5],3,20,50,
                       obstacle_model='multi_obstacle',per_building_loss_db=12)
        np.testing.assert_allclose(gain[e],expected[0],rtol=0.005,atol=1e-14)
    # Selectively reset world 1, keeping the first world/episode intact.
    old_truth=truth.copy()
    world.reset(done=np.array([0,1],dtype=np.uint8))
    next_a=world.build_wp.numpy();next_z=world.blackout_wp.numpy()
    np.testing.assert_array_equal(next_a[:10],a[:10]);np.testing.assert_array_equal(next_z[:5],z[:5])
    np.testing.assert_array_equal(world.buffers['truth'].numpy()[0],old_truth[0])
    assert not np.array_equal(next_a[10:],a[10:])
    assert not np.array_equal(next_z[5:],z[5:])
    assert np.all(world.buffers['truth'].numpy().sum(1)==25)
    c=wp.array(np.zeros((2,6,2),dtype=np.float32),dtype=wp.float32,device='cpu')
    d=wp.array(np.zeros((2,6),dtype=np.int32),dtype=wp.int32,device='cpu')
    world.step(c,d)
    assert not world.buffers['failed'].numpy().any()
    assert not world.buffers['terminated'].numpy().any()
    assert np.isfinite(world.buffers['reward'].numpy()).all()


def test_legacy_v157_warp_cpu_step_unchanged():
    import warp as wp
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    p=GPUWorldV80Params.from_yaml(V157,envs=1,device='cpu',seed=44)
    w=WarpParallelMissionV80(p)
    assert w.buffers['truth'].numpy().sum()==15
    np.testing.assert_array_equal(w.buffers['positions'].numpy()[0,6,:],[50,50,15])
    assert len(w.buildings)==5 and len(w.blackouts)==2 and w.b_stride==0 and w.bo_stride==0
    c=wp.array(np.zeros((1,6,2),dtype=np.float32),dtype=wp.float32,device='cpu')
    d=wp.array(np.zeros((1,6),dtype=np.int32),dtype=wp.int32,device='cpu')
    w.step(c,d)
    assert w.buffers['truth'].numpy().sum()==15
    assert not w.buffers['failed'].numpy().any()


def test_ds_observer_and_25_target_validation_rank():
    from scripts.gpu.p02_run_state import validation_rank
    base={k:{'mean':float(i)} for i,k in enumerate(('gcs_delivery_pct','team_coverage_pct','return'),start=1)}
    for n in (15,25):
        metrics={**base,f'full{n}_success':{'mean':.25}}
        assert validation_rank({'metrics':metrics})==(.25,1.,2.,3.)
    with pytest.raises(ValueError,match='exactly one'):
        validation_rank({'metrics':base})
    import warp as wp
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    from scripts.gpu.v178_ds_monitor import observe_done_world
    for yaml,total in ((V230,25),(V157,15)):
        world=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(yaml,envs=1,device='cpu',seed=44))
        c=wp.array(np.zeros((1,6,2),dtype=np.float32),dtype=wp.float32,device='cpu')
        d=wp.array(np.zeros((1,6),dtype=np.int32),dtype=wp.int32,device='cpu')
        world.step(c,d)
        # The observer requires a completed-world mask. Mark done only after the
        # step, without running termination or mutating the evidence ledger.
        wp.copy(world.buffers['done'],wp.array(np.ones(1,dtype=np.uint8),dtype=wp.uint8,device='cpu'))
        ds=observe_done_world(world)
        assert ds.shape==(1,3) and np.isfinite(ds).all()
        assert 0<=ds[0,0]<=total and 0<=ds[0,1]<=1 and 0<=ds[0,2]<=1


def test_real_reward_kernel_requires_25_active_targets_at_gcs():
    """Fixture injects a GCS ledger snapshot (not an oracle-trained policy)."""
    import warp as wp
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(V230,envs=1,device='cpu',seed=44))
    target_ids=np.flatnonzero(w.buffers['truth'].numpy()[0])
    assert target_ids.size==25
    c=wp.array(np.zeros((1,6,2),dtype=np.float32),dtype=wp.float32,device='cpu')
    d=wp.array(np.zeros((1,6),dtype=np.int32),dtype=wp.int32,device='cpu')
    for count in (15,25):
        pos=w.network.data['ledger_pos'].numpy()
        gen=w.network.data['ledger_gen'].numpy()
        pos[0,6,0,target_ids[:count]]=2
        gen[0,6,0,target_ids[:count]]=1
        wp.copy(w.network.data['ledger_pos'],wp.array(pos,dtype=wp.uint16,device='cpu'))
        wp.copy(w.network.data['ledger_gen'],wp.array(gen,dtype=wp.int16,device='cpu'))
        w.step(c,d)
        assert w.buffers['gcs_tp_active'].numpy().sum()==count
        assert bool(w.buffers['terminated'].numpy()[0]) == (count==25)
        assert bool(w.buffers['termination_reason'].numpy()[0] & 4) == (count==25)
