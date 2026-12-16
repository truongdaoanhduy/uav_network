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
4. Unified Runner (unified_e2e_train_eval_2xt4.py):
   - --self-test for the two canonical algorithms (matd3, masac)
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
    GpuRingReplayFP32,
    MASACConfig,
    ReturnScaledRewardNormalizerFP32,
    estimate_vram_bytes,
    radial_tanh_squash_and_log_det,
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

__all__ = [name for name in globals() if not name.startswith("__")]
