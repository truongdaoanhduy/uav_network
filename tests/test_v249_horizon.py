"""Horizon-only preset and mission time-limit contracts."""
from pathlib import Path

import numpy as np
import warp as wp
import yaml

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

CONFIGS = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs"
OLD = CONFIGS / "scenario_v242_energy220k_candidate.yaml"
NEW = CONFIGS / "scenario_v249_energy220k_h1200.yaml"


def test_h1200_changes_only_horizon():
    with OLD.open() as f:
        old = yaml.safe_load(f)
    with NEW.open() as f:
        new = yaml.safe_load(f)
    assert old.pop("safety_horizon_s") == 1000
    assert new.pop("safety_horizon_s") == 1200
    assert new == old
    assert GPUWorldV80Params.from_yaml(NEW, envs=1, device="cpu").horizon == 1200


def test_h1200_no_time_limit_at_1199_and_truncates_at_1200():
    p = GPUWorldV80Params.from_yaml(NEW, envs=1, device="cpu", seed=44)
    w = WarpParallelMissionV80(p)
    wp.copy(w.buffers["episode_step"], wp.array([1198], dtype=wp.int32, device="cpu"))
    a = wp.zeros((1, 6, 2), dtype=wp.float32, device="cpu")
    d = wp.zeros((1, 6), dtype=wp.int32, device="cpu")
    w.step(a, d)
    assert w.buffers["episode_step"].numpy().tolist() == [1199]
    assert w.buffers["done"].numpy().tolist() == [0]
    w.step(a, d)
    assert w.buffers["episode_step"].numpy().tolist() == [1200]
    assert w.buffers["truncated"].numpy().tolist() == [1]
    np.testing.assert_array_equal(w.buffers["termination_reason"].numpy(), [8])
