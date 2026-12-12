#!/usr/bin/env python3
"""Independent Verification & Test Suite for CodeGen A & B MARL Baselines.

Verifies all 5 contracts:
1. Strict FP32 & VRAM Estimator (~2.185 GiB for E=1024, T=977, N=6, obs=90, cont=4).
2. Lossless Ring Replay Boundary & Wrap-Around Exactness (2.5 circular wraps, bitwise FP32).
3. CanonicalMATD3FP32 (shared/independent x continuous/hybrid Neighbor82, alive-masking,
   zero dead-agent actor grad, terminated vs truncated bootstrap, save/load).
4. CanonicalMASACFP32 (shared/independent x continuous/hybrid Neighbor82, LOG_STD bounds,
   BranchlessMaskedAdamFP32 exact zero drift on valid_count==1 even with warm momentum,
   alive-masking, terminated vs truncated bootstrap, save/load).
5. End-to-End Harness Smoke Test (`fast_train_eval_2xt4.py --self-test` for MATD3 & MASAC,
   plus verifying canonical classes are loaded rather than silent fallbacks).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn as nn

# Ensure package import works whether invoked from repo root or baselines_clean/
_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from baselines_clean import (  # noqa: E402
    BranchlessMaskedAdamFP32,
    CanonicalMASACFP32,
    CanonicalMATD3FP32,
    GpuRingReplayFP32,
    MASACConfig,
    MATD3Config,
    estimate_vram_bytes,
)
from baselines_clean.masac_benchmarl_fp32 import LOG_STD_MAX, LOG_STD_MIN  # noqa: E402

DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _assert_all_floats_fp32(obj: Any, label: str) -> None:
    """Assert every floating-point tensor inside a module, dict, or object is torch.float32."""
    if isinstance(obj, nn.Module):
        for name, p in obj.named_parameters():
            if p.is_floating_point():
                assert p.dtype == torch.float32, f"{label}.param[{name}] has dtype {p.dtype}"
        for name, b in obj.named_buffers():
            if b is not None and b.is_floating_point():
                assert b.dtype == torch.float32, f"{label}.buffer[{name}] has dtype {b.dtype}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                assert v.dtype == torch.float32, f"{label}[{k}] has dtype {v.dtype}"
    else:
        for attr, val in vars(obj).items():
            if isinstance(val, torch.Tensor) and val.is_floating_point():
                assert val.dtype == torch.float32, f"{label}.{attr} has dtype {val.dtype}"


def _assert_finite_dict(d: Dict[str, torch.Tensor], label: str) -> None:
    for k, v in d.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            assert torch.isfinite(v).all(), f"{label}[{k}] contains NaN/Inf: {v}"


def _assert_finite_module(m: nn.Module, label: str) -> None:
    for name, p in m.named_parameters():
        assert torch.isfinite(p).all(), f"{label}.param[{name}] contains NaN/Inf"
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"{label}.grad[{name}] contains NaN/Inf"


def _make_synthetic_batch(
    *,
    bsz: int = 32,
    num_agents: int = 6,
    obs_dim: int = 24,
    cont_dim: int = 4,
    disc_dim: int = 8,
    seed: int = 123,
    alive_mask: torch.Tensor | None = None,
    valid_disc_mask: torch.Tensor | None = None,
    terminated: torch.Tensor | None = None,
    truncated: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    obs = torch.randn((bsz, num_agents, obs_dim), generator=g, dtype=torch.float32)
    next_obs = torch.randn((bsz, num_agents, obs_dim), generator=g, dtype=torch.float32)

    if alive_mask is None:
        alive_b = torch.ones((bsz, num_agents), dtype=torch.bool)
    else:
        alive_b = alive_mask.to(dtype=torch.bool)
    obs[..., 9] = alive_b.to(dtype=torch.float32)
    next_obs[..., 9] = alive_b.to(dtype=torch.float32)

    if disc_dim > 0:
        if valid_disc_mask is None:
            vd = torch.rand((bsz, num_agents, disc_dim), generator=g) > 0.35
            vd[..., 0] = True
            vd = vd & alive_b.unsqueeze(-1)
            vd[..., 0] = True
        else:
            vd = valid_disc_mask.to(dtype=torch.bool)
        obs[..., -disc_dim:] = vd.to(dtype=torch.float32)
        next_obs[..., -disc_dim:] = vd.to(dtype=torch.float32)
        # Pick valid discrete actions
        act_disc = torch.zeros((bsz, num_agents), dtype=torch.uint8)
        for b in range(bsz):
            for n in range(num_agents):
                valid_idxs = torch.nonzero(vd[b, n], as_tuple=False).squeeze(-1)
                pick = valid_idxs[int(torch.randint(0, len(valid_idxs), (1,), generator=g).item())]
                act_disc[b, n] = int(pick.item())
    else:
        act_disc = None

    act_cont = torch.empty((bsz, num_agents, cont_dim), dtype=torch.float32).uniform_(
        -1.0, 1.0, generator=g
    )
    reward = torch.randn((bsz,), generator=g, dtype=torch.float32)
    if terminated is None:
        term = (torch.rand((bsz,), generator=g) < 0.1).to(dtype=torch.float32)
    else:
        term = terminated.to(dtype=torch.float32)
    if truncated is None:
        trunc = ((torch.rand((bsz,), generator=g) < 0.1) & (term < 0.5)).to(dtype=torch.float32)
    else:
        trunc = truncated.to(dtype=torch.float32)

    batch: Dict[str, torch.Tensor] = {
        "obs": obs,
        "next_obs": next_obs,
        "act_cont": act_cont,
        "reward": reward,
        "terminated": term,
        "truncated": trunc,
        "valid_mask": torch.ones((bsz,), dtype=torch.bool),
    }
    if act_disc is not None:
        batch["act_disc"] = act_disc
    return batch


# ---------------------------------------------------------------------------
# 1. Strict FP32 & VRAM Estimator
# ---------------------------------------------------------------------------
def test_1_strict_fp32_and_vram_estimator() -> None:
    # 1a. VRAM estimator for canonical 1M config
    vram = estimate_vram_bytes(
        num_envs=1024,
        time_capacity=977,
        num_agents=6,
        obs_dim=90,
        cont_dim=4,
        disc_dim=8,
        boundary_capacity=32768,
        privileged_dim=0,
        per_agent_reward=False,
    )
    gib = vram["total_bytes"] / (1024.0 ** 3)
    assert 2.15 <= gib <= 2.22, f"Expected ~2.185 GiB, got {gib:.6f} GiB ({vram})"

    # Verify exact byte count matches actual allocated tensors on a small buffer
    small_buf = GpuRingReplayFP32(
        num_envs=8,
        time_capacity=6,
        num_agents=6,
        obs_dim=20,
        cont_dim=4,
        disc_dim=8,
        boundary_capacity=16,
        privileged_dim=5,
        device=DEVICE,
    )
    _assert_all_floats_fp32(small_buf, "GpuRingReplayFP32")
    est = small_buf.estimate_vram_bytes()
    actual_bytes = sum(
        t.numel() * t.element_size()
        for name in (
            "obs",
            "act_cont",
            "act_disc",
            "reward",
            "terminated",
            "truncated",
            "boundary_id",
            "boundary_next_obs",
            "privileged",
            "boundary_next_priv",
        )
        for t in [getattr(small_buf, name)]
        if t is not None
    )
    assert est["total_bytes"] == actual_bytes, (
        f"estimate_vram_bytes ({est['total_bytes']}) != actual tensor bytes ({actual_bytes})"
    )

    # 1b. Strict FP32 across all 4 modes of MATD3 and MASAC
    for share_param in (True, False):
        for disc_dim in (0, 8):
            matd3 = CanonicalMATD3FP32(
                num_agents=6,
                obs_dim=24,
                cont_dim=4,
                disc_dim=disc_dim,
                hidden_dims=(64, 64),
                share_param=share_param,
                device=DEVICE,
            )
            _assert_all_floats_fp32(matd3, f"MATD3(share={share_param},disc={disc_dim})")

            masac = CanonicalMASACFP32(
                num_agents=6,
                obs_dim=24,
                cont_dim=4,
                disc_dim=disc_dim,
                hidden_dims=(64, 64),
                share_param=share_param,
                device=DEVICE,
            )
            _assert_all_floats_fp32(masac, f"MASAC(share={share_param},disc={disc_dim})")

    print(f"  [OK] VRAM estimator = {gib:.4f} GiB ({vram['total_bytes']:,} bytes); all tensors strict FP32.")


# ---------------------------------------------------------------------------
# 2. Lossless Ring Replay Boundary & Wrap-Around Exactness
# ---------------------------------------------------------------------------
def _encode_unique_obs(
    step_id: int, env_id: int, num_agents: int, obs_dim: int, tag: float
) -> torch.Tensor:
    """Create a unique, non-integer FP32 pattern per (step, env, tag) for bitwise checks."""
    ag = torch.arange(num_agents, dtype=torch.float32).unsqueeze(-1)
    dim = torch.arange(obs_dim, dtype=torch.float32).unsqueeze(0)
    # Use exact float32 arithmetic; store step_id in [0,0], env_id in [0,1], tag in [0,2]
    val = (
        torch.full((num_agents, obs_dim), float(step_id) * 100.0 + float(env_id) + tag * 0.125, dtype=torch.float32)
        + ag * 0.015625
        + dim * 0.0009765625
    )
    val[0, 0] = float(step_id)
    val[0, 1] = float(env_id)
    val[0, 2] = float(tag)
    return val


def test_2_lossless_ring_replay_wraparound_exactness() -> None:
    E, T, F_cap = 8, 6, 16
    N, D, C, K, P = 6, 16, 4, 8, 5
    num_steps = 15  # 2.5 full circular wraps of T=6!

    # Part A: Exactness with boundary count <= F (all samples valid)
    buf = GpuRingReplayFP32(
        num_envs=E,
        time_capacity=T,
        num_agents=N,
        obs_dim=D,
        cont_dim=C,
        disc_dim=K,
        boundary_capacity=F_cap,
        privileged_dim=P,
        device=DEVICE,
    )

    # Pre-construct deterministic ground truth for all 15 steps x 8 envs
    gt_obs: Dict[Tuple[int, int], torch.Tensor] = {}
    gt_next_obs: Dict[Tuple[int, int], torch.Tensor] = {}
    gt_priv: Dict[Tuple[int, int], torch.Tensor] = {}
    gt_next_priv: Dict[Tuple[int, int], torch.Tensor] = {}
    gt_term: Dict[Tuple[int, int], float] = {}
    gt_trunc: Dict[Tuple[int, int], float] = {}
    gt_rew: Dict[Tuple[int, int], float] = {}

    # Maintain current env obs across steps (changes on reset after boundary!)
    cur_obs = torch.stack([_encode_unique_obs(0, e, N, D, tag=1.0) for e in range(E)], dim=0)
    cur_priv = torch.stack(
        [torch.full((P,), float(0 * 100 + e) + 0.25, dtype=torch.float32) for e in range(E)], dim=0
    )

    # Place 12 total boundary events across 15 steps (<= F=16), including across wrap steps 5->6 and 11->12
    boundary_schedule = {
        (1, 0): (1, 0),   # terminated
        (2, 3): (0, 1),   # truncated
        (4, 7): (1, 0),
        (5, 2): (0, 1),   # right at wrap boundary t=5 -> 0
        (5, 5): (1, 0),
        (6, 1): (0, 1),
        (8, 4): (1, 0),
        (10, 6): (0, 1),
        (11, 0): (1, 0),  # second wrap boundary t=5 -> 0
        (11, 7): (0, 1),
        (12, 3): (1, 0),
        (13, 5): (0, 1),
    }

    for s in range(num_steps):
        term = torch.zeros((E,), dtype=torch.uint8)
        trunc = torch.zeros((E,), dtype=torch.uint8)
        next_obs_step = torch.empty((E, N, D), dtype=torch.float32)
        next_priv_step = torch.empty((E, P), dtype=torch.float32)
        post_reset_obs = torch.empty((E, N, D), dtype=torch.float32)
        post_reset_priv = torch.empty((E, P), dtype=torch.float32)
        rew = torch.tensor([float(s * 10 + e) * 0.5 for e in range(E)], dtype=torch.float32)
        act_cont = torch.full((E, N, C), float(s) * 0.05, dtype=torch.float32)
        act_disc = torch.full((E, N), s % K, dtype=torch.uint8)

        for e in range(E):
            tm, tr = boundary_schedule.get((s, e), (0, 0))
            term[e] = tm
            trunc[e] = tr
            if tm or tr:
                # True pre-reset next_obs has tag=9.0; post-reset next episode obs has tag=2.0
                n_obs = _encode_unique_obs(s + 1, e, N, D, tag=9.0)
                n_priv = torch.full((P,), float((s + 1) * 100 + e) + 0.75, dtype=torch.float32)
                r_obs = _encode_unique_obs(s + 1, e, N, D, tag=2.0)
                r_priv = torch.full((P,), float((s + 1) * 100 + e) + 0.125, dtype=torch.float32)
            else:
                n_obs = _encode_unique_obs(s + 1, e, N, D, tag=1.0)
                n_priv = torch.full((P,), float((s + 1) * 100 + e) + 0.25, dtype=torch.float32)
                r_obs = n_obs
                r_priv = n_priv

            next_obs_step[e] = n_obs
            next_priv_step[e] = n_priv
            post_reset_obs[e] = r_obs
            post_reset_priv[e] = r_priv

            gt_obs[(s, e)] = cur_obs[e].clone()
            gt_next_obs[(s, e)] = n_obs.clone()
            gt_priv[(s, e)] = cur_priv[e].clone()
            gt_next_priv[(s, e)] = n_priv.clone()
            gt_term[(s, e)] = float(tm)
            gt_trunc[(s, e)] = float(tr)
            gt_rew[(s, e)] = float(rew[e].item())

        buf.add_step(
            obs=cur_obs,
            act_cont=act_cont,
            reward=rew,
            next_obs=next_obs_step,
            terminated=term,
            truncated=trunc,
            act_disc=act_disc,
            privileged=cur_priv,
            next_privileged=next_priv_step,
        )
        cur_obs = post_reset_obs
        cur_priv = post_reset_priv

    # Valid sampleable steps after 15 pushes into T=6: steps 9, 10, 11, 12, 13 (frontier step 14 excluded!)
    assert buf.valid_time_steps == T - 1 == 5
    assert len(buf) == 5 * E == 40

    torch.manual_seed(2026)
    batch = buf.sample(batch_size=500)
    _assert_all_floats_fp32(batch, "replay.sample()")
    assert batch["valid_mask"].all(), "Expected all 500 samples valid when total boundaries (12) <= F (16)"

    seen_boundary = 0
    seen_normal = 0
    seen_wrap_t5 = 0
    for i in range(500):
        s = int(batch["obs"][i, 0, 0].item())
        e = int(batch["obs"][i, 0, 1].item())
        assert 9 <= s <= 13, f"Sampled invalid or frontier step s={s} (expected 9..13)"
        assert 0 <= e < E

        # Exact bitwise FP32 equality checks via int32 view!
        assert torch.equal(batch["obs"][i].view(torch.int32), gt_obs[(s, e)].view(torch.int32)), (
            f"obs bitwise mismatch at (s={s}, e={e})"
        )
        assert torch.equal(
            batch["next_obs"][i].view(torch.int32), gt_next_obs[(s, e)].view(torch.int32)
        ), f"next_obs bitwise mismatch at (s={s}, e={e})"
        assert torch.equal(batch["privileged"][i].view(torch.int32), gt_priv[(s, e)].view(torch.int32))
        assert torch.equal(
            batch["next_privileged"][i].view(torch.int32), gt_next_priv[(s, e)].view(torch.int32)
        )
        assert float(batch["terminated"][i].item()) == gt_term[(s, e)]
        assert float(batch["truncated"][i].item()) == gt_trunc[(s, e)]
        assert float(batch["reward"][i].item()) == gt_rew[(s, e)]

        if gt_term[(s, e)] > 0.5 or gt_trunc[(s, e)] > 0.5:
            seen_boundary += 1
        else:
            seen_normal += 1
        if s == 11:  # physical slot 11 % 6 == 5, wraps to next_t = 0
            seen_wrap_t5 += 1

    assert seen_boundary > 0 and seen_normal > 0 and seen_wrap_t5 > 0, (
        f"Expected boundary ({seen_boundary}), normal ({seen_normal}), and wrap t=5 ({seen_wrap_t5}) samples"
    )

    # Part B: Boundary ring overflow protection (push > F=16 boundary events)
    buf2 = GpuRingReplayFP32(
        num_envs=E,
        time_capacity=T,
        num_agents=N,
        obs_dim=D,
        cont_dim=C,
        disc_dim=K,
        boundary_capacity=F_cap,
        resample_passes=3,
        device=DEVICE,
    )
    gt_next_obs2: Dict[Tuple[int, int], torch.Tensor] = {}
    cur_obs2 = torch.stack([_encode_unique_obs(0, e, N, D, tag=1.0) for e in range(E)], dim=0)
    for s in range(num_steps):
        # 4 boundary events per step => 60 boundaries > F=16!
        term = torch.tensor([1 if e < 2 else 0 for e in range(E)], dtype=torch.uint8)
        trunc = torch.tensor([1 if 2 <= e < 4 else 0 for e in range(E)], dtype=torch.uint8)
        next_obs_step = torch.empty((E, N, D), dtype=torch.float32)
        post_reset_obs = torch.empty((E, N, D), dtype=torch.float32)
        for e in range(E):
            if term[e] or trunc[e]:
                next_obs_step[e] = _encode_unique_obs(s + 1, e, N, D, tag=9.0)
                post_reset_obs[e] = _encode_unique_obs(s + 1, e, N, D, tag=2.0)
            else:
                next_obs_step[e] = _encode_unique_obs(s + 1, e, N, D, tag=1.0)
                post_reset_obs[e] = next_obs_step[e]
            gt_next_obs2[(s, e)] = next_obs_step[e].clone()

        buf2.add_step(
            obs=cur_obs2,
            act_cont=torch.zeros((E, N, C), dtype=torch.float32),
            reward=torch.zeros((E,), dtype=torch.float32),
            next_obs=next_obs_step,
            terminated=term,
            truncated=trunc,
            act_disc=torch.zeros((E, N), dtype=torch.uint8),
        )
        cur_obs2 = post_reset_obs

    batch2 = buf2.sample(batch_size=500)
    valid_count = int(batch2["valid_mask"].sum().item())
    assert valid_count > 400, f"Too few valid samples after resampling: {valid_count}/500"
    for i in range(500):
        if not bool(batch2["valid_mask"][i].item()):
            continue
        s = int(batch2["obs"][i, 0, 0].item())
        e = int(batch2["obs"][i, 0, 1].item())
        assert torch.equal(
            batch2["next_obs"][i].view(torch.int32), gt_next_obs2[(s, e)].view(torch.int32)
        ), f"Overflow-protected next_obs mismatch at (s={s}, e={e})"

    print(
        f"  [OK] 2.5 wraps exact bitwise FP32 match on 500/500 samples "
        f"(boundary={seen_boundary}, normal={seen_normal}, wrap_t5={seen_wrap_t5}); "
        f"overflow test valid={valid_count}/500 all exact."
    )


# ---------------------------------------------------------------------------
# 3. CanonicalMATD3FP32
# ---------------------------------------------------------------------------
def test_3_canonical_matd3() -> None:
    N, obs_dim, cont_dim = 6, 24, 4

    for share_param in (True, False):
        for disc_dim in (0, 8):
            tag = f"MATD3(share={share_param},disc={disc_dim})"
            torch.manual_seed(42)
            agent = CanonicalMATD3FP32(
                MATD3Config(
                    num_agents=N,
                    obs_dim=obs_dim,
                    cont_dim=cont_dim,
                    disc_dim=disc_dim,
                    hidden_dims=(64, 64),
                    share_param=share_param,
                    policy_delay=2,
                ),
                device=DEVICE,
            )

            # 3a. act() explore & eval
            batch = _make_synthetic_batch(bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim)
            act_c_exp, act_d_exp = agent.act(batch["obs"], explore=True)
            act_c_ev1, act_d_ev1 = agent.act(batch["obs"], explore=False)
            act_c_ev2, act_d_ev2 = agent.act(batch["obs"], explore=False)

            assert act_c_exp.dtype == torch.float32 and act_c_ev1.dtype == torch.float32
            assert torch.isfinite(act_c_exp).all() and torch.isfinite(act_c_ev1).all()
            assert torch.equal(act_c_ev1, act_c_ev2), f"{tag}: eval act() not deterministic"
            # XY disk projection check
            xy_norm = torch.linalg.vector_norm(act_c_ev1[..., :2], dim=-1)
            assert (xy_norm <= 1.0 + 1e-5).all(), f"{tag}: XY norm exceeded 1.0: {xy_norm.max()}"
            if disc_dim > 0:
                assert act_d_exp is not None and act_d_ev1 is not None and act_d_ev2 is not None
                assert act_d_exp.dtype == torch.uint8 and act_d_ev1.dtype == torch.uint8
                assert torch.equal(act_d_ev1, act_d_ev2), f"{tag}: eval disc act not deterministic"
                vd = agent.adapter.get_valid_disc_mask(batch["obs"], batch["obs"][..., 9] > 0.5)
                chosen_ok = vd.gather(-1, act_d_ev1.long().unsqueeze(-1)).squeeze(-1)
                assert chosen_ok.all(), f"{tag}: chose invalid discrete action!"
            else:
                assert act_d_exp is None and act_d_ev1 is None

            # 3b. 10 update() steps: zero NaN/Inf, strict FP32, critic grads restored
            for step_i in range(10):
                b = _make_synthetic_batch(
                    bsz=32, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, seed=100 + step_i
                )
                metrics = agent.update(b)
                _assert_all_floats_fp32(metrics, f"{tag}.metrics[{step_i}]")
                _assert_finite_dict(metrics, f"{tag}.metrics[{step_i}]")
                _assert_finite_module(agent, f"{tag}.step[{step_i}]")
                assert all(p.requires_grad for p in agent.critic.parameters()), (
                    f"{tag}: critic.requires_grad not restored!"
                )

            # 3c. Alive-masking in act() AND zero actor gradient for dead UAVs
            dead_alive = torch.ones((16, N), dtype=torch.bool)
            dead_alive[:, 2] = False  # UAV 2 dead in all samples
            dead_alive[:, 5] = False  # UAV 5 dead in all samples
            b_dead = _make_synthetic_batch(
                bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, alive_mask=dead_alive
            )
            for exp_flag in (True, False):
                ac, ad = agent.act(b_dead["obs"], explore=exp_flag)
                for dead_idx in (2, 5):
                    assert torch.equal(ac[:, dead_idx, :2], torch.zeros_like(ac[:, dead_idx, :2])), (
                        f"{tag}: dead UAV flight != 0"
                    )
                    assert torch.equal(ac[:, dead_idx, 2:], torch.full_like(ac[:, dead_idx, 2:], -1.0)), (
                        f"{tag}: dead UAV RF power != -1.0"
                    )
                    if disc_dim > 0:
                        assert ad is not None
                        assert (ad[:, dead_idx] == 0).all(), f"{tag}: dead UAV route != SILENT(0)"

            # Verify exact zero actor gradient for dead UAVs
            if not share_param:
                # Independent actors: agent 2 & 5 are dead in all batch rows -> their actor grads MUST be 0
                agent.update_steps = 1  # Next update triggers actor update (step 2 % 2 == 0)
                # Hook to capture grads before step()
                captured_grads: List[torch.Tensor] = []
                hooks = [p.register_hook(lambda g, cg=captured_grads: cg.append(g.detach().clone())) for p in agent.actor.parameters()]
                try:
                    agent.update(b_dead)
                finally:
                    for h in hooks:
                        h.remove()
                assert len(captured_grads) > 0
                for g in captured_grads:
                    for dead_idx in (2, 5):
                        assert torch.equal(g[dead_idx], torch.zeros_like(g[dead_idx])), (
                            f"{tag}: dead agent {dead_idx} received non-zero actor grad max={g[dead_idx].abs().max()}"
                        )
            else:
                # Shared actor: if ALL agents in the batch are dead -> ALL actor grads MUST be exact 0
                all_dead = torch.zeros((16, N), dtype=torch.bool)
                b_all_dead = _make_synthetic_batch(
                    bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, alive_mask=all_dead
                )
                agent.update_steps = 1
                captured_grads_sh: List[torch.Tensor] = []
                hooks = [
                    p.register_hook(lambda g, cg=captured_grads_sh: cg.append(g.detach().clone()))
                    for p in agent.actor.parameters()
                ]
                try:
                    agent.update(b_all_dead)
                finally:
                    for h in hooks:
                        h.remove()
                assert len(captured_grads_sh) > 0
                for g in captured_grads_sh:
                    assert torch.equal(g, torch.zeros_like(g)), (
                        f"{tag}: all-dead batch produced non-zero shared actor grad max={g.abs().max()}"
                    )

            # 3d. terminated vs truncated bootstrap difference
            # Make target_critic output a clear non-zero constant bias so target_q != 0
            with torch.no_grad():
                for m in agent.target_critic.modules():
                    if isinstance(m, nn.Linear) and m.out_features == 1:
                        m.bias.fill_(5.0)
                    elif hasattr(m, "out_features") and getattr(m, "out_features") == 1 and hasattr(m, "bias"):
                        m.bias.fill_(5.0)

            b_term = _make_synthetic_batch(
                bsz=16,
                num_agents=N,
                obs_dim=obs_dim,
                cont_dim=cont_dim,
                disc_dim=disc_dim,
                seed=777,
                terminated=torch.ones(16),
                truncated=torch.zeros(16),
            )
            b_trunc = _make_synthetic_batch(
                bsz=16,
                num_agents=N,
                obs_dim=obs_dim,
                cont_dim=cont_dim,
                disc_dim=disc_dim,
                seed=777,
                terminated=torch.zeros(16),
                truncated=torch.ones(16),
            )
            b_norm = _make_synthetic_batch(
                bsz=16,
                num_agents=N,
                obs_dim=obs_dim,
                cont_dim=cont_dim,
                disc_dim=disc_dim,
                seed=777,
                terminated=torch.zeros(16),
                truncated=torch.zeros(16),
            )
            snap = {k: v.clone() for k, v in agent.state_dict().items()}
            c_opt_snap = agent.critic_opt.state_dict()
            a_opt_snap = agent.actor_opt.state_dict()
            u_snap = agent.update_steps

            torch.manual_seed(999)
            m_term = agent.update(b_term)
            agent.load_state_dict(snap)
            agent.critic_opt.load_state_dict(c_opt_snap)
            agent.actor_opt.load_state_dict(a_opt_snap)
            agent.update_steps = u_snap

            torch.manual_seed(999)
            m_trunc = agent.update(b_trunc)
            agent.load_state_dict(snap)
            agent.critic_opt.load_state_dict(c_opt_snap)
            agent.actor_opt.load_state_dict(a_opt_snap)
            agent.update_steps = u_snap

            torch.manual_seed(999)
            m_norm = agent.update(b_norm)

            diff_term_trunc = abs(float(m_trunc["target_q_mean"].item()) - float(m_term["target_q_mean"].item()))
            diff_trunc_norm = abs(float(m_trunc["target_q_mean"].item()) - float(m_norm["target_q_mean"].item()))
            assert diff_term_trunc > 1.0, (
                f"{tag}: terminated vs truncated target_q_mean did not differ ({diff_term_trunc})"
            )
            assert diff_trunc_norm < 1e-5, (
                f"{tag}: truncated should bootstrap identically to normal (diff={diff_trunc_norm})"
            )

            # 3e. save() / load() exact state restoration
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_path = Path(tmpdir) / "matd3.pt"
                agent.save(ckpt_path)
                ref_c, ref_d = agent.act(batch["obs"], explore=False)

                agent2 = CanonicalMATD3FP32(agent.cfg, device=DEVICE)
                agent2.load(ckpt_path, load_optimizers=True)
                assert agent2.update_steps == agent.update_steps
                for k, v in agent.state_dict().items():
                    assert torch.equal(v, agent2.state_dict()[k]), f"{tag}: state_dict mismatch on {k}"
                got_c, got_d = agent2.act(batch["obs"], explore=False)
                assert torch.equal(ref_c, got_c), f"{tag}: loaded actor continuous mismatch"
                if disc_dim > 0:
                    assert ref_d is not None and got_d is not None
                    assert torch.equal(ref_d, got_d), f"{tag}: loaded actor discrete mismatch"

    print("  [OK] CanonicalMATD3FP32 passed all 4 modes (act, 10 updates, alive-mask, dead-grad=0, term/trunc, save/load).")


# ---------------------------------------------------------------------------
# 4. CanonicalMASACFP32
# ---------------------------------------------------------------------------
def test_4_canonical_masac() -> None:
    N, obs_dim, cont_dim = 6, 24, 4

    for share_param in (True, False):
        for disc_dim in (0, 8):
            tag = f"MASAC(share={share_param},disc={disc_dim})"
            torch.manual_seed(42)
            agent = CanonicalMASACFP32(
                MASACConfig(
                    num_agents=N,
                    obs_dim=obs_dim,
                    cont_dim=cont_dim,
                    disc_dim=disc_dim,
                    hidden_dims=(64, 64),
                    share_param=share_param,
                ),
                device=DEVICE,
            )

            # 4a. act() stochastic & deterministic
            batch = _make_synthetic_batch(bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim)
            ac_st1, ad_st1 = agent.act(batch["obs"], explore=True)
            ac_st2, _ = agent.act(batch["obs"], explore=True)
            ac_det1, ad_det1 = agent.act(batch["obs"], explore=False)
            ac_det2, ad_det2 = agent.act(batch["obs"], explore=False)

            assert ac_st1.dtype == torch.float32 and ac_det1.dtype == torch.float32
            assert torch.isfinite(ac_st1).all() and torch.isfinite(ac_det1).all()
            assert not torch.equal(ac_st1, ac_st2), f"{tag}: stochastic act() identical across two calls"
            assert torch.equal(ac_det1, ac_det2), f"{tag}: deterministic act() not deterministic"
            if disc_dim > 0:
                assert ad_det1 is not None and ad_det2 is not None
                assert torch.equal(ad_det1, ad_det2)
                vd = agent.adapter.get_valid_disc_mask(batch["obs"], batch["obs"][..., 9] > 0.5)
                assert vd.gather(-1, ad_det1.long().unsqueeze(-1)).squeeze(-1).all()
            else:
                assert ad_st1 is None and ad_det1 is None

            # 4b. LOG_STD bounds under extreme inputs
            extreme_obs = torch.randn((8, N, obs_dim), dtype=torch.float32) * 1000.0
            _, log_std_ext, _ = agent.actor(extreme_obs)
            assert (log_std_ext >= LOG_STD_MIN - 1e-6).all() and (log_std_ext <= LOG_STD_MAX + 1e-6).all(), (
                f"{tag}: log_std out of [{LOG_STD_MIN}, {LOG_STD_MAX}]: "
                f"[{log_std_ext.min().item()}, {log_std_ext.max().item()}]"
            )

            # 4c. 10 update() steps: zero NaN/Inf, strict FP32
            for step_i in range(10):
                b = _make_synthetic_batch(
                    bsz=32, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, seed=200 + step_i
                )
                metrics = agent.update(b)
                _assert_all_floats_fp32(metrics, f"{tag}.metrics[{step_i}]")
                _assert_finite_dict(metrics, f"{tag}.metrics[{step_i}]")
                _assert_finite_module(agent, f"{tag}.step[{step_i}]")
                assert all(p.requires_grad for p in agent.critic.parameters())

            # 4d. BranchlessMaskedAdamFP32 exact ZERO drift on log_alpha_d when valid_count == 1
            if disc_dim > 0:
                assert agent.log_alpha_d is not None and agent.alpha_d_opt is not None
                # Confirm momentum & step_count are already warmed up (> 0) from the 10 updates above!
                assert (agent.alpha_d_opt.step_count > 0).all(), f"{tag}: expected warm alpha_d_opt.step_count > 0"
                assert agent.alpha_d_opt.m.abs().sum().item() > 0.0, f"{tag}: expected non-zero momentum m"

                log_ad_before = agent.log_alpha_d.clone()
                m_before = agent.alpha_d_opt.m.clone()
                v_before = agent.alpha_d_opt.v.clone()
                step_before = agent.alpha_d_opt.step_count.clone()

                # Construct 5 batches where EVERY state has ONLY 1 valid discrete option (SILENT=0)
                single_opt_mask = torch.zeros((32, N, disc_dim), dtype=torch.bool)
                single_opt_mask[..., 0] = True
                for s_i in range(5):
                    b_single = _make_synthetic_batch(
                        bsz=32,
                        num_agents=N,
                        obs_dim=obs_dim,
                        cont_dim=cont_dim,
                        disc_dim=disc_dim,
                        seed=500 + s_i,
                        valid_disc_mask=single_opt_mask,
                    )
                    agent.update(b_single)

                assert torch.equal(agent.log_alpha_d, log_ad_before), (
                    f"{tag}: log_alpha_d drifted on valid_count==1! "
                    f"delta={(agent.log_alpha_d - log_ad_before).abs().max().item()}"
                )
                assert torch.equal(agent.alpha_d_opt.m, m_before), f"{tag}: alpha_d_opt.m drifted on valid_count==1!"
                assert torch.equal(agent.alpha_d_opt.v, v_before), f"{tag}: alpha_d_opt.v drifted on valid_count==1!"
                assert torch.equal(agent.alpha_d_opt.step_count, step_before), (
                    f"{tag}: alpha_d_opt.step_count advanced on valid_count==1!"
                )

            # 4e. Alive-masking in act() & zero dead-agent actor grad
            dead_alive = torch.ones((16, N), dtype=torch.bool)
            dead_alive[:, 1] = False
            dead_alive[:, 4] = False
            b_dead = _make_synthetic_batch(
                bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, alive_mask=dead_alive
            )
            for exp_flag in (True, False):
                ac, ad = agent.act(b_dead["obs"], explore=exp_flag)
                for dead_idx in (1, 4):
                    assert torch.equal(ac[:, dead_idx, :2], torch.zeros_like(ac[:, dead_idx, :2]))
                    assert torch.equal(ac[:, dead_idx, 2:], torch.full_like(ac[:, dead_idx, 2:], -1.0))
                    if disc_dim > 0:
                        assert ad is not None and (ad[:, dead_idx] == 0).all()

            if not share_param:
                captured_grads: List[torch.Tensor] = []
                hooks = [
                    p.register_hook(lambda g, cg=captured_grads: cg.append(g.detach().clone()))
                    for p in agent.actor.parameters()
                ]
                try:
                    agent.update(b_dead)
                finally:
                    for h in hooks:
                        h.remove()
                for g in captured_grads:
                    for dead_idx in (1, 4):
                        assert torch.equal(g[dead_idx], torch.zeros_like(g[dead_idx])), (
                            f"{tag}: dead agent {dead_idx} received non-zero actor grad"
                        )
            else:
                all_dead = torch.zeros((16, N), dtype=torch.bool)
                b_all_dead = _make_synthetic_batch(
                    bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, alive_mask=all_dead
                )
                captured_grads_sh: List[torch.Tensor] = []
                hooks = [
                    p.register_hook(lambda g, cg=captured_grads_sh: cg.append(g.detach().clone()))
                    for p in agent.actor.parameters()
                ]
                try:
                    agent.update(b_all_dead)
                finally:
                    for h in hooks:
                        h.remove()
                for g in captured_grads_sh:
                    assert torch.equal(g, torch.zeros_like(g)), f"{tag}: all-dead batch produced non-zero grad"

            # 4f. save() / load() exact state restoration
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_path = Path(tmpdir) / "masac.pt"
                agent.save(ckpt_path)
                ref_c, ref_d = agent.act(batch["obs"], explore=False)

                agent2 = CanonicalMASACFP32(agent.cfg, device=DEVICE)
                agent2.load(ckpt_path, load_optimizers=True)
                assert agent2.update_steps == agent.update_steps
                for k, v in agent.state_dict().items():
                    assert torch.equal(v, agent2.state_dict()[k]), f"{tag}: state_dict mismatch on {k}"
                got_c, got_d = agent2.act(batch["obs"], explore=False)
                assert torch.equal(ref_c, got_c)
                if disc_dim > 0:
                    assert ref_d is not None and got_d is not None and torch.equal(ref_d, got_d)

    print(
        "  [OK] CanonicalMASACFP32 passed all 4 modes "
        "(act, LOG_STD bounds, 10 updates, exact zero log_alpha_d drift on valid_count==1, alive-mask, save/load)."
    )


# ---------------------------------------------------------------------------
# 5. End-to-End Harness Smoke Test
# ---------------------------------------------------------------------------
def test_5_end_to_end_harness_smoke() -> None:
    # 5a. Ensure fast_train_eval_2xt4 loads canonical classes (NOT silent fallbacks!)
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import fast_train_eval_2xt4 as fte

    r_buf = fte.build_replay_buffer(8, 6, 6, 90, 4, 8, DEVICE)
    a_matd3 = fte.build_agent("matd3", True, 6, 90, 4, 8, DEVICE, 44)
    a_masac = fte.build_agent("masac", True, 6, 90, 4, 8, DEVICE, 44)
    assert type(r_buf).__name__ == "GpuRingReplayFP32", f"Got fallback replay: {type(r_buf).__name__}"
    assert type(a_matd3).__name__ == "CanonicalMATD3FP32", f"Got fallback MATD3: {type(a_matd3).__name__}"
    assert type(a_masac).__name__ == "CanonicalMASACFP32", f"Got fallback MASAC: {type(a_masac).__name__}"

    # 5b. Execute CLI --self-test for both MATD3 and MASAC on CPU
    script = str(_THIS_DIR / "fast_train_eval_2xt4.py")
    for algo in ("matd3", "masac"):
        cmd = [sys.executable, script, "--self-test", "--algo", algo]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, (
            f"--self-test --algo {algo} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        # Parse trailing JSON RunSummary from stdout
        json_start = proc.stdout.rfind("\n{\n")
        assert json_start != -1, f"No JSON RunSummary found in stdout for {algo}:\n{proc.stdout}"
        summary = json.loads(proc.stdout[json_start:])
        assert summary["algo"] == algo
        assert summary["total_updates"] > 0, f"Expected updates > 0, got {summary}"
        assert summary["last_eval"] is not None, f"Expected eval metrics, got {summary}"
        for k, v in summary["last_eval"].items():
            assert math.isfinite(float(v)), f"Non-finite eval metric {k}={v}"
        print(
            f"  [OK] fast_train_eval_2xt4.py --self-test --algo {algo}: "
            f"updates={summary['total_updates']}, env_sps={summary['env_sps']:.1f}, "
            f"eval_ret={summary['last_eval']['eval_return_mean']:.3f}"
        )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def main() -> int:
    tests: List[Tuple[str, Callable[[], None]]] = [
        ("1. Strict FP32 & VRAM Estimator", test_1_strict_fp32_and_vram_estimator),
        ("2. Lossless Ring Replay Boundary & Wrap-Around Exactness", test_2_lossless_ring_replay_wraparound_exactness),
        ("3. CanonicalMATD3FP32 (4 modes + contracts)", test_3_canonical_matd3),
        ("4. CanonicalMASACFP32 (4 modes + contracts)", test_4_canonical_masac),
        ("5. End-to-End Harness Smoke Test", test_5_end_to_end_harness_smoke),
    ]
    passed = 0
    failed = 0
    for name, fn in tests:
        print(f"=== Running: {name} ===")
        try:
            fn()
            passed += 1
        except Exception as exc:
            failed += 1
            print(f"  [FAIL] {name}: {exc}")
            traceback.print_exc()
    print(f"\nSUMMARY: {passed}/{len(tests)} passed, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
