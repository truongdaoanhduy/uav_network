"""V264: active rooftop profile must satisfy the same strict V254 geometry rules."""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_v254_40_targets import assert_scene
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

SCENE = "research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml"


@pytest.mark.parametrize("seed", [44, 45, 11224])
def test_active_rooftop_geometry_selective_reset_and_mapping(seed):
    envs = 16
    w = WarpParallelMissionV80(GPUWorldV80Params.from_yaml(SCENE, envs=envs, device="cpu", seed=seed))
    assert w.params.obstacle_model == "rooftop_knife_edge"
    assert w.params.horizon == 1200
    assert_scene(w)
    before = (w.build_wp.numpy().reshape(envs,20,5).copy(), w.blackout_wp.numpy().reshape(envs,7,3).copy(),
              w.buffers["truth"].numpy().copy())
    done = np.zeros(envs, dtype=np.uint8)
    done[3] = 1
    w.reset(done)
    assert_scene(w)
    for was, now in zip(before, (w.build_wp.numpy().reshape(envs,20,5), w.blackout_wp.numpy().reshape(envs,7,3),
                                 w.buffers["truth"].numpy())):
        np.testing.assert_array_equal(was[:3], now[:3])
        np.testing.assert_array_equal(was[4:], now[4:])
    assert int(w.buffers["episode_id"].numpy()[3]) == 2
