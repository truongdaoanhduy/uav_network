"""Tests for V426 CCLR Python/PyTorch EnvRewardContext and B1 AoI reward hook (91D)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from baselines_clean.cclr_env_context_v426 import (
    EnvRewardContext,
    PreResetBlackoutCaptureV426,
    build_env_reward_context,
)
from baselines_clean.reward_shaping_v426 import (
    apply_reward_shaping_v426,
    compute_b1_aoi_penalty,
    load_llm_reward_fn,
)


def _dummy_ctx(*, staleness: list[list[float]], alive: list[list[bool]]) -> EnvRewardContext:
    n = len(staleness)
    base = torch.full((n,), 25.0, dtype=torch.float32)
    return EnvRewardContext(
        base_reward=base,
        blackout_staleness_norm=torch.tensor(staleness, dtype=torch.float32),
        alive_mask=torch.tensor(alive, dtype=torch.bool),
        mean_aoi_steps=torch.zeros(n, dtype=torch.float32),
        coverage_ratio=torch.full((n,), 0.5, dtype=torch.float32),
        gcs_info_gain=torch.zeros(n, dtype=torch.float32),
        gcs_offered=torch.full((n,), 10.0, dtype=torch.float32),
        gcs_received=torch.full((n,), 9.0, dtype=torch.float32),
        mac_retry_timeouts=torch.zeros(n, dtype=torch.float32),
        radio_energy_j=torch.full((n,), 0.2, dtype=torch.float32),
        collision_events=torch.zeros(n, dtype=torch.float32),
        oob_events=torch.zeros(n, dtype=torch.float32),
        step_idx=10,
        horizon=200,
        num_agents=6,
    )


def test_b1_aoi_penalty_exact_formula_and_zero_weight_identity():
    ctx = _dummy_ctx(
        staleness=[
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],  # all 6 alive -> mean = 0.5
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],  # 3 alive at 1.0, 3 dead -> 3/6 = 0.5
        ],
        alive=[
            [True, True, True, True, True, True],
            [True, True, True, False, False, False],
        ],
    )
    # w_aoi = 0.0 -> exact identity (bit-exact V425)
    shaped0, delta0 = apply_reward_shaping_v426(ctx, w_aoi=0.0)
    assert shaped0 is ctx.base_reward
    assert torch.equal(delta0, torch.zeros_like(ctx.base_reward))

    # w_aoi = 15.0 -> -15.0 * 0.5 = -7.5
    p15 = compute_b1_aoi_penalty(ctx, w_aoi=15.0)
    assert torch.allclose(p15, torch.tensor([-7.5, -7.5]))
    shaped15, delta15 = apply_reward_shaping_v426(ctx, w_aoi=15.0)
    assert torch.allclose(delta15, torch.tensor([-7.5, -7.5]))
    assert torch.allclose(shaped15, torch.tensor([17.5, 17.5]))

    # w_aoi = 30.0 -> -30.0 * 0.5 = -15.0
    shaped30, delta30 = apply_reward_shaping_v426(ctx, w_aoi=30.0)
    assert torch.allclose(delta30, torch.tensor([-15.0, -15.0]))
    assert torch.allclose(shaped30, torch.tensor([10.0, 10.0]))


def test_cclr_llm_reward_loader_validation_and_clamping(tmp_path: Path):
    ctx = _dummy_ctx(
        staleness=[[0.5] * 6, [1.0] * 6],
        alive=[[True] * 6, [True] * 6],
    )
    script = tmp_path / 'llm_reward_r1.py'
    script.write_text(
        'import torch\n'
        'def compute_reward_delta(ctx):\n'
        '    staleness = ctx.blackout_staleness_norm.mean(dim=-1)\n'
        '    return -20.0 * staleness + 2.0 * ctx.coverage_ratio\n',
        encoding='utf8',
    )
    fn = load_llm_reward_fn(script)
    shaped, delta = apply_reward_shaping_v426(ctx, w_aoi=0.0, llm_reward_fn=fn)
    # env0: -20*0.5 + 1.0 = -9.0; env1: -20*1.0 + 1.0 = -19.0
    assert torch.allclose(delta, torch.tensor([-9.0, -19.0]))
    assert torch.allclose(shaped, torch.tensor([16.0, 6.0]))

    # Clamping guard against runaway LLM reward scaling
    huge_fn = load_llm_reward_fn(
        'def compute_reward_delta(ctx):\n    return -500.0 * ctx.coverage_ratio\n'
    )
    _, clamped = apply_reward_shaping_v426(ctx, llm_reward_fn=huge_fn, max_abs_delta=50.0)
    assert torch.allclose(clamped, torch.tensor([-50.0, -50.0]))

    # Non-finite or wrong-shape guard
    bad_shape = load_llm_reward_fn('def compute_reward_delta(ctx):\n    return ctx.blackout_staleness_norm\n')
    with pytest.raises(ValueError, match='shape'):
        apply_reward_shaping_v426(ctx, llm_reward_fn=bad_shape)

    nan_fn = load_llm_reward_fn('import torch\ndef compute_reward_delta(ctx):\n    return torch.full_like(ctx.base_reward, float("nan"))\n')
    with pytest.raises(ValueError, match='finite'):
        apply_reward_shaping_v426(ctx, llm_reward_fn=nan_fn)

    for bad_bound in (float('nan'), float('inf'), -1.0, True):
        with pytest.raises(ValueError, match='max_abs_delta'):
            apply_reward_shaping_v426(ctx, max_abs_delta=bad_bound)


def test_build_context_fallback_without_warp_capture():
    info = {
        'aoi': torch.tensor([15.0, 60.0]),
        'coverage': torch.tensor([0.2, 0.8]),
        'gcs_information_gain': torch.tensor([1.0, 2.0]),
        'gcs_offered': torch.tensor([5.0, 5.0]),
        'gcs_received': torch.tensor([4.0, 5.0]),
        'mac_retry_timeouts': torch.tensor([0.0, 1.0]),
        'radio_energy_j': torch.tensor([0.1, 0.2]),
        'collision': torch.tensor([0.0, 0.0]),
        'out_of_bounds': torch.tensor([0.0, 0.0]),
    }
    base = torch.tensor([10.0, 20.0])
    ctx = build_env_reward_context(base, info, step_idx=5, horizon=200, capture=None)
    # 15/30 = 0.5, 60/30 clamped to 1.0
    assert torch.allclose(ctx.blackout_staleness_norm[0], torch.full((6,), 0.5))
    assert torch.allclose(ctx.blackout_staleness_norm[1], torch.full((6,), 1.0))


def test_smoke_train_with_b1_w_aoi_v426_preserves_91d(tmp_path: Path):
    from scripts.presets.selected_v424 import main

    out = tmp_path / 'matd3_b1'
    rc = main([
        'train', '--algo', 'matd3', '--device', 'cpu', '--profile', 'smoke',
        '--outer-steps', '8', '--checkpoint-dir', str(out),
        '--w-aoi-v426', '15.0',
    ])
    assert rc == 0
    report = json.loads((out / 'complete_v424.json').read_text(encoding='utf8'))
    assert report['w_aoi_v426'] == pytest.approx(15.0)
    arch = json.loads((out / 'actor_bank/architecture_v424.json').read_text(encoding='utf8'))
    assert arch['model_config']['obs_dim'] == 91
