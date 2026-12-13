"""Retired UAVs emit missing obstacle observations, independent of location."""
import numpy as np
import pytest
from dataclasses import replace
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332


def test_dead_neighbor82_uav_has_only_missing_obstacle_sentinels():
    w = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    center = w.build_wp.numpy()[0, :2]
    pos = w.buffers['positions'].numpy().copy()
    pos[0, 0, :2] = pos[0, 1, :2] = center
    w.buffers['positions'].assign(pos)
    battery = w.buffers['battery'].numpy().copy()
    battery[0, 0] = 0.0
    w.buffers['battery'].assign(battery)
    obs = obstacle3_from_world_v332(w, learner_device='cpu').numpy()
    np.testing.assert_array_equal(obs[0, 0], 1.0)
    assert np.any(obs[0, 1] != 1.0), 'The live control UAV must see the building'


@pytest.mark.parametrize('radius', [200.0, 225.0, 250.0])
def test_obstacle_wrapper_accepts_full_validated_fov_range(radius):
    w = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    w.params = replace(w.params, fov_radius_m=radius)
    obs = obstacle3_from_world_v332(w, learner_device='cpu')
    assert obs.shape == (1, 6, 30)
    assert np.isfinite(obs.numpy()).all()
