#!/usr/bin/env python3
"""Independent Verification & Test Suite for CodeGen A & B MARL Baselines.

Verifies all 5 contracts:
1. Strict FP32 & VRAM Estimator (~2.187 GiB for E=1024, T=977, N=6, obs=90, cont=4).
2. Ring Replay Boundary & Wrap-Around Exactness (bounded by F) (2.5 circular wraps, bitwise FP32).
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

__all__ = [name for name in globals() if not name.startswith("__")]
