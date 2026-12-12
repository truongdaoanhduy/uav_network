"""V254 40-target additive scene: exact geometry, safety, reproducible reset and RF."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from zhang_xue.configuration.loader import load_scenario
from scripts.experiments.v251_compare_rf import validate_profiles
from scripts.experiments.v254_compare_rf import PROFILES

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'research/zhang_xue/configs'
BASE = CONFIGS / 'scenario_v253_energy220k_h1200_h100_b20_legacy12.yaml'
NEW = PROFILES['legacy12']


def test_v254_is_an_additive_40_target_scene_and_rf_pair_is_pure():
    a = asdict(load_scenario(BASE))
    b = asdict(load_scenario(NEW))
    assert {k for k in a if a[k] != b[k]} == {'num_targets'}
    assert (a['num_targets'], b['num_targets']) == (30, 40)
    assert (b['num_uavs'], b['num_targets'], b['num_blackouts']) == (6, 40, 7)
    assert (b['uav_alt_m'], b['rect_building_height_m'], b['safety_horizon_s']) == (100., 110., 1200)
    assert (b['pd'], b['pf']) == (.9, .1)
    assert b['blackout_shape'] == 'circle_m'
    validate_profiles(PROFILES, (100, 110, .90, .10, 1200))
    assert load_scenario(BASE).num_buildings == 20 and load_scenario(BASE).num_targets == 30


@pytest.mark.parametrize('invalid_count', [29, 35, 39, 41])
def test_v254_unsupported_target_counts_rejected(invalid_count):
    with pytest.raises(ValueError, match=r'allowed \(buildings,targets,blackouts\)'):
        load_scenario(NEW, (f'num_targets={invalid_count}',))


def assert_scene(w):
    e_count = w.envs
    b = w.build_wp.numpy().reshape(e_count, 20, 5)
    z = w.blackout_wp.numpy().reshape(e_count, 7, 3)
    p = w.buffers['positions'].numpy()[:, :6, :2]
    t = w.buffers['truth'].numpy()
    legal = w.buffers['target_legal_mask'].numpy()
    assert not w.buffers['geometry_error'].numpy().any()
    assert not w.buffers['failed'].numpy().any()
    assert t.shape == (e_count, 400)
    assert (t.sum(1) == 40).all()
    assert w.buffers['obs'].shape == (e_count, 6, 549)
    assert np.isfinite(w.buffers['obs'].numpy()).all()
    assert np.all((b[:, :, 2] * 2 >= 70) & (b[:, :, 2] * 2 <= 120))
    assert np.all((-b[:, :, 3] * 2 >= 80) & (-b[:, :, 3] * 2 <= 140))
    assert np.all(b[:, :, 4] == 110)
    assert np.all((z[:, :, 2] >= 100) & (z[:, :, 2] <= 140))
    for e in range(e_count):
        rect = b[e]
        bo = z[e]
        xy = p[e]
        assert (np.linalg.norm(xy, axis=1) <= 150 + 0.001).all()
        for i in range(6):
            for j in range(i):
                assert np.linalg.norm(xy[i] - xy[j]) > 50 - .001
        # Rectangle footprints avoid each other, independent of blackout intersections.
        for i in range(20):
            for j in range(i):
                assert (abs(rect[i, 0] - rect[j, 0]) >= rect[i, 2] + rect[j, 2] + 19.99 or
                        abs(rect[i, 1] - rect[j, 1]) >= -rect[i, 3] - rect[j, 3] + 19.99)
        centers = (bo[:, :2].astype(np.float64) + .5) * 50
        for i in range(7):
            for j in range(i):
                assert np.linalg.norm(centers[i] - centers[j]) >= bo[i, 2] + bo[j, 2] - .001
        for px, py in xy:
            assert not np.any((abs(px - rect[:, 0]) <= rect[:, 2]) &
                              (abs(py - rect[:, 1]) <= -rect[:, 3]))
            assert not np.any(np.sum((centers - [px, py]) ** 2, axis=1) <= bo[:, 2] ** 2)
        c = np.flatnonzero(t[e])
        assert legal[e, c].all()
        tx = (c % 20 + .5) * 50.
        ty = (c // 20 + .5) * 50.
        assert (tx*tx + ty*ty >= 201.**2).all()
        for x, y in zip(tx, ty):
            assert not np.any((abs(x - rect[:, 0]) <= rect[:, 2]) &
                              (abs(y - rect[:, 1]) <= -rect[:, 3]))
    return b, z


@pytest.mark.parametrize('device,envs', [('cpu', 16), ('cuda:0', 128)])
def test_v254_actual_warp_reset_and_selective_reset(device, envs):
    wp = pytest.importorskip('warp')
    if device == 'cuda:0' and not wp.is_cuda_available():
        pytest.skip('CUDA not available on Sandbox')
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
    w = WarpParallelMissionV80(GPUWorldV80Params.from_yaml(NEW, envs=envs, device=device, seed=44))
    assert_scene(w)
    original = (w.build_wp.numpy().reshape(envs, 20, 5).copy(),
                w.blackout_wp.numpy().reshape(envs, 7, 3).copy(),
                w.buffers['truth'].numpy().copy())
    reset_mask = np.zeros(envs, dtype=np.uint8)
    reset_mask[envs // 2] = 1
    w.reset(reset_mask)
    assert_scene(w)
    for prev, now in zip(original, (w.build_wp.numpy().reshape(envs, 20, 5),
                                    w.blackout_wp.numpy().reshape(envs, 7, 3),
                                    w.buffers['truth'].numpy())):
        np.testing.assert_array_equal(prev[reset_mask == 0], now[reset_mask == 0])
    ep = w.buffers['episode_id'].numpy()
    assert np.array_equal(ep, 1 + reset_mask)


def test_v254_40_targets_numpy_cpu_runtime():
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    c = load_scenario(NEW)
    w = ZhangXue7NodePacketEnv(c, seed=44)
    w.reset(seed=44)
    assert len(w.buildings) == 20 and len(w.blackout_centers) == 7
    assert len(np.flatnonzero(w.true_targets)) == 40
    for _ in range(3):
        obs, state, mask, reward, done, truncated, info = w.step(
            np.zeros((6, 2), np.float32), np.zeros(6, np.int32))
        assert obs.shape == (6, 549)
        assert np.isfinite(obs).all() and np.isfinite(reward)
        assert not info.get('safety_violation', False)
        assert not done and not truncated


def test_v254_same_seed_preserves_20_building_geometry_and_target_legal_mask():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
    old = WarpParallelMissionV80(GPUWorldV80Params.from_yaml(BASE, envs=32, device='cpu', seed=11224))
    new = WarpParallelMissionV80(GPUWorldV80Params.from_yaml(NEW, envs=32, device='cpu', seed=11224))
    for x, y in ((old.build_wp, new.build_wp), (old.blackout_wp, new.blackout_wp),
                 (old.buffers['positions'], new.buffers['positions']),
                 (old.buffers['target_legal_mask'], new.buffers['target_legal_mask'])):
        np.testing.assert_array_equal(x.numpy(), y.numpy())
    assert np.all(old.buffers['truth'].numpy().sum(1) == 30)
    assert np.all(new.buffers['truth'].numpy().sum(1) == 40)
    assert old.buffers['obs'].shape == new.buffers['obs'].shape == (32, 6, 549)


def test_v254_only_allowed_tuple_40_targets_20_buildings():
    for cfg, new_t, new_b in ((NEW, 35, 20), (NEW, 40, 15), (NEW, 40, 21)):
        with pytest.raises(ValueError):
            load_scenario(cfg, (f'num_targets={new_t}', f'num_buildings={new_b}'))
