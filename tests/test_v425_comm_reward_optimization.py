"""Verify V425 paper-backed comm-aware reward (AoI + airtime + freshness) contract."""
from __future__ import annotations

import math
from pathlib import Path
import pytest
import torch
import warp as wp

from baselines_clean.runtime_v424 import make_world_v424, close_world_v424
from scripts.presets.selected_v424 import SelectedBaselineV424

ROOT = Path(__file__).resolve().parents[1]


def test_selected_v424_yaml_enables_comm_aware_reward():
    cfg = SelectedBaselineV424.load(ROOT / 'configs/baselines/selected_v424.yaml')
    assert cfg.continuous_aoi_penalty_w == pytest.approx(10.0)
    assert cfg.lambda_b == pytest.approx(100.0)
    assert cfg.w_aoi == pytest.approx(2.0)


def test_v424_world_comm_reward_active_and_backward_compatible():
    # Default weights stay 0.0 when omitted (backward compatibility for V424 unit tests).
    env0 = make_world_v424(num_envs=1, horizon=10, device='cpu', seed=44)
    try:
        assert env0.world.params.continuous_aoi_penalty_w == 0.0
        assert env0.world.params.lambda_b == 0.0
        assert env0.world.params.w_aoi == 0.0
        assert env0._scenario_rule_v424.contract['continuous_aoi_penalty_w'] == 0.0
        assert env0._scenario_rule_v424.contract['lambda_b'] == 0.0
        assert env0._scenario_rule_v424.contract['w_aoi'] == 0.0
    finally:
        close_world_v424(env0)

    # Active comm-aware weights propagate into world.params, contract, and GPU reward_components.
    env = make_world_v424(
        num_envs=2, horizon=20, device='cpu', seed=44,
        e_max_j=220000.0, battery_drain_enabled=False,
        continuous_aoi_penalty_w=10.0, lambda_b=100.0, w_aoi=2.0,
    )
    try:
        assert env.world.params.continuous_aoi_penalty_w == pytest.approx(10.0)
        assert env.world.params.lambda_b == pytest.approx(100.0)
        assert env.world.params.w_aoi == pytest.approx(2.0)
        assert env._scenario_rule_v424.contract['continuous_aoi_penalty_w'] == pytest.approx(10.0)
        assert env._scenario_rule_v424.contract['lambda_b'] == pytest.approx(100.0)
        assert env._scenario_rule_v424.contract['w_aoi'] == pytest.approx(2.0)

        env.reset(seed=44)
        aoi_sum = 0.0
        air_sum = 0.0
        for t in range(10):
            cont = torch.zeros((2, 6, 5), dtype=torch.float32)
            ang = 2.0 * math.pi * t / 20.0
            cont[..., 0] = 0.2 * math.cos(ang)
            cont[..., 1] = 0.2 * math.sin(ang)
            cont[..., 2:] = 0.5
            disc = torch.full((2, 6), 7, dtype=torch.int64)
            env.step(cont, disc, auto_reset=False)
            rc = wp.to_torch(env.world.buffers['reward_components'])
            air_sum += float(rc[:, 6].mean())
            aoi_sum += float(rc[:, 7].mean())
        assert aoi_sum < -1.0, f'Expected negative AoI penalty, got {aoi_sum}'
        assert air_sum < -0.1, f'Expected negative airtime penalty, got {air_sum}'
    finally:
        close_world_v424(env)


def test_v424_comm_reward_rejects_invalid_weights():
    for bad in (-1.0, float('nan'), float('inf'), True):
        with pytest.raises(ValueError):
            env = make_world_v424(
                num_envs=1, horizon=8, device='cpu', seed=44,
                continuous_aoi_penalty_w=bad,
            )
            close_world_v424(env)
