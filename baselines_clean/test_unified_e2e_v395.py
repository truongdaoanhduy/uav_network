"""Comprehensive End-to-End Verification Suite for V395 Unified FP32 MARL Stack.

Covers:
1. T3-LIMIT-07: Exact 2D Radial-Tanh Unit-Disk Jacobian (finite-difference check
   across r in [1e-6, 5.0] with max_abs_err < 1e-4, zero-NaN gradients at u=(0,0)
   and u=(50,0), plus CanonicalMASACFP32(xy_geometry="radial_disk") 5 updates).
2. T3-LIMIT-05: GpuRingReplayFP32 boundary ring telemetry (boundary_overflow_count,
   last_valid_sample_ratio, normal & overflow stress, reset, VRAM estimator, state_dict).
3. Normalization FP32: EmpiricalObsNormalizerFP32 & ReturnScaledRewardNormalizerFP32
   (strict FP32, Welford/Chan accuracy, masked updates, exclude_indices, done reset,
   state_dict/load_state_dict).
4. FastMATD3SimbaV2FP32: strict FP32, continuous & Neighbor82 hybrid, C51 projection,
   alive-masking, terminated vs truncated, 10 updates, save/load.
5. FlashMASACDistFP32: strict FP32, continuous & Neighbor82 hybrid, radial-disk ||a_xy||<1,
   C51 & HL-Gauss distributional soft-Bellman, BranchlessMaskedAdamFP32 zero-drift on
   valid_count == 1, alive-masking, terminated vs truncated, 10 updates, save/load.
6. Unified Runner (unified_e2e_train_eval_2xt4.py):
   - --self-test for ALL 4 algorithms (matd3, masac, fast_matd3_simbav2, flash_masac_dist)
   - T3-LIMIT-06: Exact Checkpoint Save & Resume (6 steps uninterrupted vs 3 -> save ->
     --resume-from -> 3 steps) asserting exact actor/critic weight equality.
   - T3-LIMIT-04: Real Terminal Matured-PDR Eval verifying matured-PDR, AoI, coverage,
     energy, and collision keys are populated cleanly.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch

from baselines_clean import (
    CanonicalMASACFP32,
    EmpiricalObsNormalizerFP32,
    FastMATD3SimbaV2Config,
    FastMATD3SimbaV2FP32,
    FlashMASACDistConfig,
    FlashMASACDistFP32,
    GpuRingReplayFP32,
    MASACConfig,
    ReturnScaledRewardNormalizerFP32,
    c51_categorical_projection,
    c51_soft_bellman_projection,
    estimate_vram_bytes,
    hl_gauss_target_probs,
    radial_tanh_squash_and_log_det,
    radial_tanh_xy,
)
from baselines_clean.unified_e2e_train_eval_2xt4 import (
    SyntheticNeighbor82Env,
    evaluate_vectorized,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
UNIFIED_RUNNER = Path(__file__).resolve().parent / "unified_e2e_train_eval_2xt4.py"


def _assert_all_fp32(module: torch.nn.Module, name: str) -> None:
    for pname, p in module.named_parameters():
        assert p.dtype == torch.float32, f"{name}.param[{pname}] dtype={p.dtype}"
    for bname, b in module.named_buffers():
        assert b.dtype in (torch.float32, torch.bool, torch.int64, torch.int32), (
            f"{name}.buffer[{bname}] unexpected dtype={b.dtype}"
        )


def _make_synthetic_batch(
    *,
    bsz: int = 32,
    num_agents: int = 4,
    obs_dim: int = 24,
    cont_dim: int = 4,
    disc_dim: int = 8,
    alive_idx: int = 0,
    single_valid_only: bool = False,
    dead_agent_idx: int | None = None,
    terminated_val: float = 0.0,
    truncated_val: float = 0.0,
    seed: int = 123,
) -> Dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    obs = torch.randn((bsz, num_agents, obs_dim), generator=gen, dtype=torch.float32) * 0.5
    next_obs = torch.randn((bsz, num_agents, obs_dim), generator=gen, dtype=torch.float32) * 0.5
    obs[..., alive_idx] = 1.0
    next_obs[..., alive_idx] = 1.0
    if dead_agent_idx is not None:
        obs[:, dead_agent_idx, alive_idx] = 0.0
        next_obs[:, dead_agent_idx, alive_idx] = 0.0

    # Neighbor82ActionAdapter reads the discrete valid route mask from obs[..., -disc_dim:]
    if disc_dim > 0:
        mask_start = obs_dim - disc_dim
        obs[..., mask_start:] = 0.0
        next_obs[..., mask_start:] = 0.0
        obs[..., mask_start] = 1.0
        next_obs[..., mask_start] = 1.0
        if not single_valid_only:
            rand_m = (torch.rand((bsz, num_agents, disc_dim - 1), generator=gen) > 0.4).to(
                torch.float32
            )
            obs[..., mask_start + 1 :] = rand_m
            next_obs[..., mask_start + 1 :] = rand_m

    act_cont = torch.tanh(
        torch.randn((bsz, num_agents, cont_dim), generator=gen, dtype=torch.float32)
    )
    batch: Dict[str, torch.Tensor] = {
        "obs": obs,
        "next_obs": next_obs,
        "act_cont": act_cont,
        "reward": torch.randn((bsz,), generator=gen, dtype=torch.float32),
        "terminated": torch.full((bsz,), terminated_val, dtype=torch.float32),
        "truncated": torch.full((bsz,), truncated_val, dtype=torch.float32),
        "valid_mask": torch.ones((bsz,), dtype=torch.bool),
    }
    if disc_dim > 0:
        if single_valid_only:
            batch["act_disc"] = torch.zeros((bsz, num_agents), dtype=torch.uint8)
        else:
            batch["act_disc"] = torch.randint(
                0, disc_dim, (bsz, num_agents), generator=gen, dtype=torch.uint8
            )
    return batch


def _parse_trailing_json(stdout: str) -> Dict[str, Any]:
    """Parse the JSON summary printed at the end of unified_e2e_train_eval_2xt4.py stdout."""
    idx = stdout.rfind("\n{")
    if idx == -1:
        idx = stdout.find("{")
    assert idx != -1, f"No JSON object found in stdout:\n{stdout}"
    return json.loads(stdout[idx:].strip())


# ===========================================================================
# 1. Exact 2D Radial-Tanh Unit-Disk Jacobian (T3-LIMIT-07)
# ===========================================================================
@pytest.mark.parametrize(
    "fn_name,fn",
    [
        ("masac.radial_tanh_squash_and_log_det", radial_tanh_squash_and_log_det),
        ("flash.radial_tanh_xy", radial_tanh_xy),
    ],
)
def test_radial_tanh_jacobian_finite_difference_and_stability(fn_name: str, fn: Any) -> None:
    """Numerical central finite-difference Jacobian vs analytical log_det_xy across r in [1e-6, 5.0]."""
    radii = np.concatenate(
        [
            np.geomspace(1e-6, 1e-2, 20),
            np.linspace(0.02, 5.0, 40),
        ]
    )
    angles = np.linspace(0.0, 2.0 * math.pi, len(radii), endpoint=False)
    ux = radii * np.cos(angles)
    uy = radii * np.sin(angles)
    u_np = np.stack([ux, uy], axis=-1)

    # Analytical in strict FP32
    u_fp32 = torch.tensor(u_np, dtype=torch.float32)
    a_xy, log_det_analytical = fn(u_fp32)
    assert a_xy.dtype == torch.float32
    assert log_det_analytical.dtype == torch.float32
    assert torch.isfinite(a_xy).all() and torch.isfinite(log_det_analytical).all()
    norms = torch.linalg.vector_norm(a_xy, dim=-1)
    assert (norms < 1.0).all(), f"{fn_name}: norm >= 1.0 found: {norms.max().item()}"

    # Central finite-difference Jacobian in FP64
    def map_fp64(u: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(u, axis=-1, keepdims=True)
        scale = np.where(r > 1e-12, np.tanh(r) / np.where(r > 1e-12, r, 1.0), 1.0)
        return u * scale

    eps = 1e-6
    ex = np.array([eps, 0.0], dtype=np.float64)
    ey = np.array([0.0, eps], dtype=np.float64)
    da_dx = (map_fp64(u_np + ex) - map_fp64(u_np - ex)) / (2.0 * eps)
    da_dy = (map_fp64(u_np + ey) - map_fp64(u_np - ey)) / (2.0 * eps)
    det_fd = da_dx[:, 0] * da_dy[:, 1] - da_dx[:, 1] * da_dy[:, 0]
    assert np.all(det_fd > 0.0)
    log_det_fd = np.log(det_fd)

    max_abs_err = float(np.max(np.abs(log_det_analytical.numpy() - log_det_fd)))
    assert max_abs_err < 1e-4, f"{fn_name}: max_abs_err={max_abs_err:.3e} >= 1e-4"

    # Zero-NaN backward at u=(0,0) and extreme u=(50,0)
    u_edge = torch.tensor(
        [[0.0, 0.0], [1e-7, -1e-7], [50.0, 0.0], [-40.0, 30.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    a_edge, ld_edge = fn(u_edge)
    assert torch.isfinite(a_edge).all()
    assert torch.isfinite(ld_edge).all()
    loss = a_edge.sum() + ld_edge.sum()
    loss.backward()
    assert u_edge.grad is not None and torch.isfinite(u_edge.grad).all(), (
        f"{fn_name}: non-finite gradient at edge points: {u_edge.grad}"
    )


@pytest.mark.parametrize("share_param", [True, False])
def test_canonical_masac_radial_disk_5_updates(share_param: bool) -> None:
    """CanonicalMASACFP32(xy_geometry='radial_disk') runs 5 updates with zero NaN/Inf and ||a_xy|| < 1."""
    torch.manual_seed(17)
    cfg = MASACConfig(
        num_agents=4,
        obs_dim=24,
        cont_dim=4,
        disc_dim=8,
        hidden_dims=(64, 64),
        share_param=share_param,
        alive_obs_idx=0,
        xy_geometry="radial_disk",
    )
    agent = CanonicalMASACFP32(cfg, device="cpu")
    _assert_all_fp32(agent, f"CanonicalMASACFP32(radial_disk, share={share_param})")

    batch = _make_synthetic_batch(bsz=32, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=8, seed=7)
    cont, disc = agent.act(batch["obs"], explore=True)
    assert cont.dtype == torch.float32
    xy_norm = torch.linalg.vector_norm(cont[..., :2], dim=-1)
    assert (xy_norm < 1.0).all(), f"radial_disk violated unit disk: max_norm={xy_norm.max().item()}"
    assert disc is not None

    for step in range(5):
        b = _make_synthetic_batch(bsz=32, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=8, seed=100 + step)
        metrics = agent.update(b)
        for k, v in metrics.items():
            assert torch.isfinite(v).all(), f"Non-finite metric {k}={v} at step {step}"
    for pname, p in agent.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite param {pname} after 5 updates"


# ===========================================================================
# 2. Boundary Ring Telemetry (T3-LIMIT-05)
# ===========================================================================
def test_gpu_ring_replay_boundary_telemetry_normal_and_overflow() -> None:
    """Verify boundary_overflow_count and last_valid_sample_ratio under normal & overflow stress."""
    E, T, N, O, C, D, F = 8, 12, 3, 10, 4, 8, 16
    replay = GpuRingReplayFP32(
        num_envs=E,
        time_capacity=T,
        num_agents=N,
        obs_dim=O,
        cont_dim=C,
        disc_dim=D,
        boundary_capacity=F,
        resample_passes=0,  # disable resampling to directly observe overwritten ratio
        device="cpu",
    )

    # Exact VRAM byte accounting check
    est = estimate_vram_bytes(
        num_envs=E,
        time_capacity=T,
        num_agents=N,
        obs_dim=O,
        cont_dim=C,
        disc_dim=D,
        boundary_capacity=F,
    )
    actual_bytes = sum(
        v.numel() * v.element_size() for v in vars(replay).values() if isinstance(v, torch.Tensor)
    )
    assert actual_bytes == est["total_bytes"], f"VRAM mismatch: actual={actual_bytes} vs est={est['total_bytes']}"

    # Phase 1: Normal regime (<= F boundary writes -> overflow_count == 0, valid_ratio == 1.0)
    obs = torch.zeros((E, N, O), dtype=torch.float32)
    act_c = torch.zeros((E, N, C), dtype=torch.float32)
    act_d = torch.zeros((E, N), dtype=torch.uint8)
    rew = torch.ones((E,), dtype=torch.float32)
    zeros_u8 = torch.zeros((E,), dtype=torch.uint8)
    ones_u8 = torch.ones((E,), dtype=torch.uint8)

    for step in range(4):
        next_obs = torch.full((E, N, O), float(step + 1), dtype=torch.float32)
        term = ones_u8 if step in (1, 3) else zeros_u8  # 2 * 8 = 16 == F boundaries (no overflow)
        replay.add_step(obs, act_c, rew, next_obs, term, zeros_u8, act_disc=act_d)
        obs = next_obs

    t_dev = replay.boundary_telemetry_tensors()
    assert t_dev["boundary_overflow_count"].dtype == torch.int64
    assert t_dev["last_valid_sample_ratio"].dtype == torch.float32
    assert int(t_dev["boundary_overflow_count"].item()) == 0

    b_norm = replay.sample(64)
    assert b_norm["valid_mask"].all()
    tele_norm = replay.boundary_telemetry()
    assert tele_norm["boundary_overflow_count"] == 0.0
    assert tele_norm["last_valid_sample_ratio"] == pytest.approx(1.0, abs=1e-6)

    # Phase 2: Overflow stress (> F boundary writes -> overflow_count > 0, valid_ratio < 1.0)
    for step in range(4, 10):
        next_obs = torch.full((E, N, O), float(step + 1), dtype=torch.float32)
        replay.add_step(obs, act_c, rew, next_obs, ones_u8, zeros_u8, act_disc=act_d)
        obs = next_obs

    tele_ovf = replay.boundary_telemetry()
    # Total boundaries = 16 + 6*8 = 64; overflow = 64 - 16 = 48
    assert tele_ovf["boundary_ptr"] == 64.0
    assert tele_ovf["boundary_overflow_count"] == 48.0

    b_ovf = replay.sample(512)
    tele_after = replay.boundary_telemetry()
    expected_ratio = float(b_ovf["valid_mask"].to(torch.float32).mean().item())
    assert tele_after["last_valid_sample_ratio"] == pytest.approx(expected_ratio, abs=1e-5)
    assert tele_after["last_valid_sample_ratio"] < 1.0

    # State dict roundtrip preserves telemetry exactly
    sd = replay.state_dict()
    replay2 = GpuRingReplayFP32(
        num_envs=E,
        time_capacity=T,
        num_agents=N,
        obs_dim=O,
        cont_dim=C,
        disc_dim=D,
        boundary_capacity=F,
        resample_passes=0,
        device="cpu",
    )
    replay2.load_state_dict(sd)
    assert replay2.boundary_telemetry() == tele_after

    # Reset clears telemetry cleanly
    replay2.reset()
    tele_reset = replay2.boundary_telemetry()
    assert tele_reset["boundary_overflow_count"] == 0.0
    assert tele_reset["last_valid_sample_ratio"] == 1.0
    assert tele_reset["samples_drawn"] == 0.0


# ===========================================================================
# 3. Normalization FP32
# ===========================================================================
def test_empirical_obs_normalizer_fp32_welford_and_state_dict() -> None:
    """EmpiricalObsNormalizerFP32: strict FP32, Welford accuracy, masking, exclude_indices, state_dict."""
    torch.manual_seed(42)
    obs_dim = 12
    norm = EmpiricalObsNormalizerFP32(obs_dim, eps=1e-2, clip=5.0, exclude_indices=[0, 11], device="cpu")
    _assert_all_fp32(norm, "EmpiricalObsNormalizerFP32")

    chunks = [torch.randn((17, 4, obs_dim), dtype=torch.float32) * 3.0 + 7.5 for _ in range(5)]
    masks = [(torch.rand((17, 4)) > 0.25) for _ in range(5)]

    for x, m in zip(chunks, masks):
        norm.update(x, mask=m)

    all_x = torch.cat([x.reshape(-1, obs_dim) for x in chunks], dim=0)
    all_m = torch.cat([m.reshape(-1) for m in masks], dim=0)
    valid_x = all_x[all_m]

    expected_mean = valid_x.mean(dim=0)
    expected_var = valid_x.var(dim=0, unbiased=False)
    assert torch.allclose(norm.mean, expected_mean, atol=1e-4, rtol=1e-4)
    assert torch.allclose(norm.var, expected_var, atol=1e-3, rtol=1e-3)
    assert float(norm.count.item()) == float(valid_x.shape[0])

    # Excluded indices must pass through untouched; others clipped to [-5, 5]
    probe = torch.randn((4, 3, obs_dim), dtype=torch.float32) * 100.0
    out = norm.normalize(probe)
    assert out.dtype == torch.float32
    assert torch.equal(out[..., 0], probe[..., 0])
    assert torch.equal(out[..., 11], probe[..., 11])
    assert out[..., 1:11].abs().max().item() <= 5.0 + 1e-6

    # state_dict / load_state_dict exact roundtrip
    norm2 = EmpiricalObsNormalizerFP32(obs_dim, eps=1e-2, clip=5.0, exclude_indices=[0, 11], device="cpu")
    norm2.load_state_dict(norm.state_dict())
    assert torch.equal(norm.normalize(probe), norm2.normalize(probe))


def test_return_scaled_reward_normalizer_fp32_and_state_dict() -> None:
    """ReturnScaledRewardNormalizerFP32: strict FP32, exact G_r recursion, done reset, state_dict."""
    torch.manual_seed(99)
    E, gamma, g_max, eps = 16, 0.99, 10.0, 1e-8
    rn = ReturnScaledRewardNormalizerFP32(num_envs=E, gamma=gamma, g_max=g_max, eps=eps, device="cpu")
    _assert_all_fp32(rn, "ReturnScaledRewardNormalizerFP32")

    g_ref = torch.zeros((E,), dtype=torch.float32)
    g_max_ref = 0.0
    g_history = []
    for _ in range(10):
        r = torch.randn((E,), dtype=torch.float32) * 2.0 + 1.0
        done = (torch.rand((E,)) > 0.7).to(torch.float32)
        rn.update(r, done)
        transition_return = gamma * g_ref + r
        g_max_ref = max(g_max_ref, float(transition_return.abs().max().item()))
        g_history.append(transition_return.clone())
        g_ref = torch.where(done.bool(), torch.zeros_like(transition_return), transition_return)

    all_g = torch.cat(g_history, dim=0)
    expected_var = float(all_g.var(unbiased=False).item())
    expected_denom = max(math.sqrt(expected_var + eps), g_max_ref / g_max)

    assert torch.allclose(rn.G_r, g_ref, atol=1e-5)
    assert float(rn.G_r_max.item()) == pytest.approx(g_max_ref, rel=1e-5, abs=1e-5)
    assert float(rn.get_scale().item()) == pytest.approx(expected_denom, rel=1e-4, abs=1e-4)

    r_test = torch.tensor([1.0, -2.5, 4.0], dtype=torch.float32)
    scaled = rn.scale(r_test)
    assert scaled.dtype == torch.float32
    assert torch.allclose(scaled, r_test / expected_denom, rtol=1e-4, atol=1e-4)

    # state_dict / load_state_dict roundtrip
    rn2 = ReturnScaledRewardNormalizerFP32(num_envs=E, gamma=gamma, g_max=g_max, eps=eps, device="cpu")
    rn2.load_state_dict(rn.state_dict())
    assert torch.equal(rn.scale(r_test), rn2.scale(r_test))
    assert torch.equal(rn.G_r, rn2.G_r)


# ===========================================================================
# 4. FastMATD3SimbaV2FP32
# ===========================================================================
def test_c51_categorical_projection_simplex_and_bounds() -> None:
    """c51_categorical_projection outputs exact probability simplex with bounded support."""
    z = torch.linspace(-10.0, 10.0, 101, dtype=torch.float32)
    logits = torch.randn((16, 101), dtype=torch.float32)
    next_probs = torch.softmax(logits, dim=-1)
    rewards = torch.tensor([-50.0, -5.0, 0.0, 3.5, 50.0] + [1.0] * 11, dtype=torch.float32)
    not_terminated = torch.ones((16,), dtype=torch.float32)
    not_terminated[0] = 0.0
    not_terminated[4] = 0.0

    proj = c51_categorical_projection(
        next_probs, rewards, not_terminated, z, gamma=0.99, v_min=-10.0, v_max=10.0
    )
    assert proj.dtype == torch.float32
    assert proj.shape == (16, 101)
    assert (proj >= 0.0).all()
    assert torch.allclose(proj.sum(dim=-1), torch.ones((16,), dtype=torch.float32), atol=1e-5)
    # Terminated extreme rewards clamp to v_min / v_max bins
    assert proj[0, 0].item() == pytest.approx(1.0, abs=1e-5)
    assert proj[4, -1].item() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("disc_dim", [0, 8])
@pytest.mark.parametrize("share_param", [True, False])
def test_fast_matd3_simbav2_fp32_e2e(disc_dim: int, share_param: bool) -> None:
    """FastMATD3SimbaV2FP32: FP32, cont & hybrid, alive-mask, term vs trunc, 10 updates, save/load."""
    torch.manual_seed(2026)
    cfg = FastMATD3SimbaV2Config(
        num_agents=4,
        obs_dim=24,
        cont_dim=4,
        disc_dim=disc_dim,
        actor_hidden_dim=64,
        critic_hidden_dim=64,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=51,
        share_param=share_param,
        alive_obs_idx=0,
        policy_delay=2,
        num_envs=8,
    )
    agent = FastMATD3SimbaV2FP32(cfg, device="cpu")
    _assert_all_fp32(agent, f"FastMATD3SimbaV2(disc={disc_dim}, share={share_param})")

    # Normalizer update + act
    b0 = _make_synthetic_batch(bsz=8, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=disc_dim, seed=1)
    agent.update_normalizers(b0["obs"], b0["reward"], b0["terminated"])
    cont, disc = agent.act(b0["obs"], explore=True)
    assert cont.dtype == torch.float32 and cont.shape == (8, 4, 4)
    if disc_dim > 0:
        assert disc is not None and disc.shape == (8, 4)
    else:
        assert disc is None

    # Terminated vs truncated produces different critic loss/targets
    b_term = _make_synthetic_batch(
        bsz=16, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=disc_dim,
        terminated_val=1.0, truncated_val=0.0, seed=55,
    )
    b_trunc = _make_synthetic_batch(
        bsz=16, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=disc_dim,
        terminated_val=0.0, truncated_val=1.0, seed=55,
    )
    snap = {k: v.clone() for k, v in agent.state_dict().items()}
    opt_a = agent.actor_opt.state_dict()
    opt_c = agent.critic_opt.state_dict()
    m_term = agent.update(b_term)
    agent.load_state_dict(snap)
    agent.actor_opt.load_state_dict(opt_a)
    agent.critic_opt.load_state_dict(opt_c)
    agent.update_steps = 0
    m_trunc = agent.update(b_trunc)
    assert not torch.allclose(m_term["critic_loss"], m_trunc["critic_loss"]), (
        "FastMATD3SimbaV2 failed to distinguish terminated vs truncated bootstrap"
    )

    # Alive-masking: dead agent gets zero actor gradient when independent (share_param=False)
    if not share_param:
        b_dead = _make_synthetic_batch(
            bsz=16, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=disc_dim,
            dead_agent_idx=2, seed=77,
        )
        agent.update_steps = 1  # next step triggers actor update (policy_delay=2)
        agent.update(b_dead)
        for name, p in agent.actor.named_parameters():
            if p.grad is not None and p.ndim >= 2 and p.shape[0] == 4:
                assert torch.all(p.grad[2] == 0.0), f"Dead agent 2 got nonzero grad in {name}"

    # 10 updates with zero NaN/Inf
    for step in range(10):
        b = _make_synthetic_batch(bsz=16, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=disc_dim, seed=200 + step)
        metrics = agent.update(b)
        for k, v in metrics.items():
            assert torch.isfinite(v).all(), f"Non-finite {k}={v} at step {step}"

    # save() / load() roundtrip
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "fast_matd3.pt"
        agent.save(ckpt)
        agent2 = FastMATD3SimbaV2FP32(cfg, device="cpu")
        agent2.load(ckpt)
        c1, d1 = agent.act(b0["obs"], explore=False)
        c2, d2 = agent2.act(b0["obs"], explore=False)
        assert torch.equal(c1, c2)
        if disc_dim > 0:
            assert torch.equal(d1, d2)


# ===========================================================================
# 5. FlashMASACDistFP32
# ===========================================================================
def test_c51_soft_bellman_and_hl_gauss_targets() -> None:
    """Verify C51 soft-Bellman projection and HL-Gauss target distributions form valid simplices."""
    z = torch.linspace(-10.0, 10.0, 51, dtype=torch.float32)
    next_probs = torch.softmax(torch.randn((12, 51), dtype=torch.float32), dim=-1)
    rewards = torch.randn((12,), dtype=torch.float32)
    entropy_bonus = torch.rand((12,), dtype=torch.float32) * 0.5
    not_terminated = torch.ones((12,), dtype=torch.float32)
    not_terminated[0] = 0.0

    p_c51 = c51_soft_bellman_projection(
        next_probs, rewards, not_terminated, entropy_bonus, z, gamma=0.99, v_min=-10.0, v_max=10.0
    )
    assert p_c51.dtype == torch.float32
    assert (p_c51 >= 0.0).all()
    assert torch.allclose(p_c51.sum(dim=-1), torch.ones((12,), dtype=torch.float32), atol=1e-5)

    bin_edges = torch.linspace(-10.0, 10.0, 52, dtype=torch.float32)
    p_hl = hl_gauss_target_probs(rewards, bin_edges, sigma_ratio=0.75, v_min=-10.0, v_max=10.0)
    assert p_hl.dtype == torch.float32
    assert p_hl.shape == (12, 51)
    assert (p_hl >= 0.0).all()
    assert torch.allclose(p_hl.sum(dim=-1), torch.ones((12,), dtype=torch.float32), atol=1e-5)


@pytest.mark.parametrize("disc_dim", [0, 8])
@pytest.mark.parametrize("share_param", [True, False])
@pytest.mark.parametrize("dist_loss", ["c51", "hl_gauss"])
def test_flash_masac_dist_fp32_e2e(disc_dim: int, share_param: bool, dist_loss: str) -> None:
    """FlashMASACDistFP32: FP32, radial-disk ||a_xy||<1, zero-drift valid_count==1, 10 updates, save/load."""
    torch.manual_seed(3030)
    cfg = FlashMASACDistConfig(
        num_agents=4,
        obs_dim=24,
        cont_dim=4,
        disc_dim=disc_dim,
        actor_hidden_dim=64,
        critic_hidden_dim=64,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=51,
        dist_loss=dist_loss,
        xy_geometry="radial_disk",
        share_param=share_param,
        alive_obs_idx=0,
        num_envs=8,
    )
    agent = FlashMASACDistFP32(cfg, device="cpu")
    _assert_all_fp32(agent, f"FlashMASACDist(disc={disc_dim}, share={share_param}, {dist_loss})")

    b0 = _make_synthetic_batch(bsz=8, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=disc_dim, seed=2)
    agent.update_normalizers(b0["obs"], b0["reward"], b0["terminated"])
    cont, disc = agent.act(b0["obs"], explore=True)
    assert cont.dtype == torch.float32
    xy_norm = torch.linalg.vector_norm(cont[..., :2], dim=-1)
    assert (xy_norm < 1.0).all(), f"FlashMASAC radial_disk violated unit disk: max={xy_norm.max().item()}"

    # Zero-drift on valid_count == 1 for log_alpha_d & BranchlessMaskedAdamFP32
    if disc_dim > 0:
        b_norm = _make_synthetic_batch(bsz=16, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=disc_dim, seed=11)
        agent.update(b_norm)

        la_before = agent.log_alpha_d.clone()
        m_before = agent.alpha_d_opt.m.clone()
        v_before = agent.alpha_d_opt.v.clone()
        s_before = agent.alpha_d_opt.step_count.clone()

        b_single = _make_synthetic_batch(
            bsz=16, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=disc_dim,
            single_valid_only=True, seed=12,
        )
        for _ in range(3):
            agent.update(b_single)

        assert torch.equal(agent.log_alpha_d, la_before), "log_alpha_d drifted on valid_count == 1!"
        assert torch.equal(agent.alpha_d_opt.m, m_before), "alpha_d_opt.m drifted on valid_count == 1!"
        assert torch.equal(agent.alpha_d_opt.v, v_before), "alpha_d_opt.v drifted on valid_count == 1!"
        assert torch.equal(agent.alpha_d_opt.step_count, s_before), "alpha_d_opt.step_count drifted!"

    # Alive-masking: dead agent has zero grad on independent actor
    if not share_param:
        b_dead = _make_synthetic_batch(
            bsz=16, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=disc_dim,
            dead_agent_idx=1, seed=88,
        )
        agent.update(b_dead)
        for name, p in agent.actor.named_parameters():
            if p.grad is not None and p.ndim >= 2 and p.shape[0] == 4:
                assert torch.all(p.grad[1] == 0.0), f"Dead agent 1 got nonzero grad in {name}"

    # 10 updates with zero NaN/Inf
    for step in range(10):
        b = _make_synthetic_batch(bsz=16, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=disc_dim, seed=300 + step)
        metrics = agent.update(b)
        for k, v in metrics.items():
            assert torch.isfinite(v).all(), f"Non-finite {k}={v} at step {step}"

    # save() / load() roundtrip
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "flash_masac.pt"
        agent.save(ckpt)
        agent2 = FlashMASACDistFP32(cfg, device="cpu")
        agent2.load(ckpt)
        c1, d1 = agent.act(b0["obs"], explore=False)
        c2, d2 = agent2.act(b0["obs"], explore=False)
        assert torch.equal(c1, c2)
        if disc_dim > 0:
            assert torch.equal(d1, d2)


# ===========================================================================
# 6. Unified Runner: --self-test, Exact Checkpoint Resume (T3-LIMIT-06),
#    and Real Terminal Matured-PDR Eval (T3-LIMIT-04)
# ===========================================================================
@pytest.mark.parametrize("algo", ["matd3", "masac", "fast_matd3_simbav2", "flash_masac_dist"])
def test_unified_runner_self_test_all_4_algos(algo: str) -> None:
    """unified_e2e_train_eval_2xt4.py --self-test passes for all 4 algorithms and populates terminal eval metrics."""
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            sys.executable,
            str(UNIFIED_RUNNER),
            "--self-test",
            "--algo",
            algo,
            "--device",
            "cpu",
            "--checkpoint-dir",
            tmp,
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"--self-test failed for {algo}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

        summary = _parse_trailing_json(proc.stdout)
        assert summary["algo"] == algo
        assert summary["total_updates"] > 0
        last_eval = summary["last_eval"]
        assert last_eval is not None
        for key in (
            "eval_matured_pdr_pct",
            "eval_aoi_mean",
            "eval_coverage_mean",
            "eval_energy_mean",
            "eval_collision_rate",
            "eval_return_mean",
        ):
            assert key in last_eval, f"Missing terminal eval key {key} for {algo}"
            assert math.isfinite(last_eval[key]), f"Non-finite {key}={last_eval[key]} for {algo}"


@pytest.mark.parametrize("algo", ["matd3", "masac", "fast_matd3_simbav2", "flash_masac_dist"])
def test_unified_runner_exact_checkpoint_save_and_resume(algo: str) -> None:
    """T3-LIMIT-06: 6 steps uninterrupted vs 3 steps -> save -> --resume-from -> 3 steps; exact weight equality."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dir_unint = tmp_path / f"unint_{algo}"
        dir_split1 = tmp_path / f"split1_{algo}"
        dir_split2 = tmp_path / f"split2_{algo}"

        common = [
            sys.executable,
            str(UNIFIED_RUNNER),
            "--algo",
            algo,
            "--self-test",
            "--mode",
            "single_gpu",
            "--device",
            "cpu",
            "--seed",
            "7",
            "--num-envs",
            "8",
            "--eval-envs",
            "4",
            "--replay-steps-per-env",
            "32",
            "--boundary-capacity",
            "32",
            "--batch-size",
            "16",
            "--utd",
            "2",
            "--warmup-outer-steps",
            "2",
            "--horizon",
            "12",
            "--eval-interval",
            "100",
            "--log-interval",
            "100",
            "--save-full-checkpoint",
        ]

        tag = f"{algo}_seed7_E8_T32_cpu"

        # Run A: 6 uninterrupted outer steps
        r_a = subprocess.run(
            common + ["--outer-steps", "6", "--checkpoint-dir", str(dir_unint)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_a.returncode == 0, f"Uninterrupted run failed ({algo}):\n{r_a.stdout}\n{r_a.stderr}"

        # Run B1: 3 outer steps + save full checkpoint
        r_b1 = subprocess.run(
            common + ["--outer-steps", "3", "--checkpoint-dir", str(dir_split1)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_b1.returncode == 0, f"Split-1 run failed ({algo}):\n{r_b1.stdout}\n{r_b1.stderr}"
        ckpt_step3 = dir_split1 / f"{tag}_full_session.pt"
        assert ckpt_step3.exists(), f"Missing step-3 checkpoint: {ckpt_step3}"

        # Run B2: resume from step 3 -> run to step 6
        r_b2 = subprocess.run(
            common
            + [
                "--outer-steps",
                "6",
                "--resume-from",
                str(ckpt_step3),
                "--checkpoint-dir",
                str(dir_split2),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_b2.returncode == 0, f"Split-2 resume run failed ({algo}):\n{r_b2.stdout}\n{r_b2.stderr}"

        ckpt_unint = torch.load(
            str(dir_unint / f"{tag}_full_session.pt"), map_location="cpu", weights_only=False
        )
        ckpt_resumed = torch.load(
            str(dir_split2 / f"{tag}_full_session.pt"), map_location="cpu", weights_only=False
        )

        assert ckpt_unint["step"] == ckpt_resumed["step"] == 6
        assert ckpt_unint["total_updates"] == ckpt_resumed["total_updates"]
        assert ckpt_unint["total_updates"] > 0

        sd_a = ckpt_unint["agent_state"]["model_state_dict"]
        sd_b = ckpt_resumed["agent_state"]["model_state_dict"]
        assert set(sd_a.keys()) == set(sd_b.keys())
        for k in sorted(sd_a.keys()):
            assert torch.equal(sd_a[k], sd_b[k]), (
                f"Resume mismatch on {algo} tensor '{k}': "
                f"max_abs_diff={(sd_a[k].float() - sd_b[k].float()).abs().max().item():.3e}"
            )


def test_real_terminal_matured_pdr_eval_keys_and_bounds() -> None:
    """T3-LIMIT-04: evaluate_vectorized populates terminal matured-PDR, AoI, coverage, energy, collision cleanly."""
    torch.manual_seed(11)
    env = SyntheticNeighbor82Env(
        num_envs=16,
        num_agents=6,
        obs_dim=90,
        cont_dim=4,
        disc_dim=8,
        horizon=20,
        device="cpu",
    )
    cfg = FlashMASACDistConfig(
        num_agents=6,
        obs_dim=90,
        cont_dim=4,
        disc_dim=8,
        actor_hidden_dim=32,
        critic_hidden_dim=32,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=21,
    )
    agent = FlashMASACDistFP32(cfg, device="cpu")
    res = evaluate_vectorized(agent, env, horizon=20, seed=10_000, eval_tail_silent_steps=6)

    required_keys = (
        "eval_matured_pdr_pct",
        "eval_aoi_mean",
        "eval_coverage_mean",
        "eval_energy_mean",
        "eval_collision_rate",
        "eval_gcs_offered",
        "eval_gcs_received",
        "eval_return_mean",
        "eval_ep_len_mean",
    )
    for k in required_keys:
        assert k in res, f"Missing eval key {k}"
        assert math.isfinite(res[k]), f"Non-finite eval key {k}={res[k]}"

    assert 0.0 <= res["eval_matured_pdr_pct"] <= 100.0
    assert 0.0 <= res["eval_coverage_mean"] <= 1.0
    assert 0.0 <= res["eval_collision_rate"] <= 1.0
    assert res["eval_energy_mean"] >= 0.0
    assert res["eval_aoi_mean"] >= 0.0


def test_eval_vectorized_zero_sync_and_nonzero_matured_pdr() -> None:
    """T3-LIMIT-04: evaluate_vectorized has 0 .item() syncs in loop and reports >0 matured PDR when GCS TX occurs."""
    class _AlwaysGcsTxAgent:
        def act(self, obs: torch.Tensor, *, explore: bool = False):
            e, n, _ = obs.shape
            cont = torch.zeros((e, n, 4), dtype=torch.float32, device=obs.device)
            disc = torch.full((e, n), 7, dtype=torch.uint8, device=obs.device)  # route 7 = GCS TX
            return cont, disc

    orig_item = torch.Tensor.item
    item_calls = []

    def _track_item(self, *a, **kw):
        item_calls.append(1)
        return orig_item(self, *a, **kw)

    env = SyntheticNeighbor82Env(
        num_envs=16, num_agents=6, obs_dim=90, cont_dim=4, disc_dim=8, horizon=24, device="cpu"
    )
    torch.Tensor.item = _track_item
    try:
        res = evaluate_vectorized(_AlwaysGcsTxAgent(), env, horizon=24, seed=10_000, eval_tail_silent_steps=6)
    finally:
        torch.Tensor.item = orig_item

    assert len(item_calls) == 0, f"evaluate_vectorized called .item() {len(item_calls)} times"
    assert res["eval_gcs_offered"] > 0.0
    assert res["eval_gcs_received"] > 0.0
    assert 0.0 < res["eval_matured_pdr_pct"] <= 100.0
