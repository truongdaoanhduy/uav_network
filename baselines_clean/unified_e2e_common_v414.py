#!/usr/bin/env python3
"""Unified End-to-End Kaggle 2xT4 Strict-FP32 Training & Vectorized Evaluation Runner.

Supports exactly two canonical off-policy CTDE MARL algorithms:
  - ``matd3`` -> CanonicalMATD3FP32
  - ``masac`` -> CanonicalMASACFP32

Resolves all runner gaps identified by Scout A & B:
  1. Exact Full Checkpoint Save & ``--resume-from`` (``T3-LIMIT-06``): saves and restores
     agent (weights, targets, optimizers, normalizers), replay buffer, Warp world (via
     ``world.export_state_dict()`` or ``world_arrays``) or synthetic env, adapter priors,
     ``step``, ``total_updates``, ``obs``, and all RNG states (``random``, ``numpy``,
     ``torch``, ``cuda``) with atomic ``.tmp -> .replace()`` writes.
  2. Full-policy terminal evaluation with ``auto_reset=False``: all episode
     KPIs and cutoff PDR are captured before reset. V418 reports unresolved
     packets explicitly; matured PDR is defined only for TTL-mature cohorts.
  3. Uniform Random Warmup before ``learning_starts`` (``[-1, 1]`` continuous + uniform
     valid discrete routes) instead of untrained actor + small noise.
  4. Zero-Sync Warp Adapter (``strict_host_checks=False``, removes redundant ``obs_pre``
     read, caches reflection & imports in ``__init__``).
  5. Fixes ``dual_seed`` flag forwarding (``--self-test``, ``--algo``, etc.),
     ``train_plus_async_eval`` (syncing ``obs_norm`` alongside actor weights),
     ``single_gpu``, deterministic ``build_agent(..., seed=seed)``, and final-window SPS.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import multiprocessing as mp
import os
import queue
import random
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_REPO_ROOT), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines_clean.domain5_kpis_v404 import mean_blackout_age_alive_v404, metric_active_v404

# Physical RF constants for Neighbor82 (V394 contract).
P_MIN_W: float = 0.025
P_MAX_W: float = 0.100
P_ACK_MAX_W: float = 0.100
ALIVE_OBS_INDEX: int = 9
NUM_AGENTS_DEFAULT: int = 6
DISC_DIM_DEFAULT: int = 8  # 0=SILENT, 1..6=UAV0..5, 7=GCS

ALL_ALGOS: Tuple[str, ...] = ("matd3", "masac", "maddpg", "mappo", "facmac")
FULL_CKPT_SCHEMA: str = "V395_UNIFIED_E2E_FULL_SESSION"

# Immutable training contract: allow increasing --outer-steps and changing
# output paths, but do not silently resume a different numerical experiment.
_CHECKPOINT_CONFIG_KEYS = (
    "algo", "seed", "share_param", "num_envs", "replay_steps_per_env",
    "boundary_capacity", "batch_size", "utd", "tau", "warmup_outer_steps",
    "horizon", "obs_dim", "cont_dim", "disc_dim", "use_warp_world",
    "reward_mode", "xy_geometry", "strict_host_checks", "compile",
    "eval_envs", "eval_interval", "eval_horizon", "eval_tail_silent_steps",
    "training_fig10_metrics", "actor_snapshot_every",
    "training_top20", "top20_min_episodes", "pre_tanh_reg",
)


def _checkpoint_config(args: argparse.Namespace, seed: int) -> Dict[str, Any]:
    result = {key: (int(seed) if key == "seed" else getattr(args,key,0.) if key=="pre_tanh_reg" else getattr(args, key))
            for key in _CHECKPOINT_CONFIG_KEYS}
    if getattr(args,"contact_rule","v420")!="v420":result["contact_rule"]=args.contact_rule
    if float(getattr(args,"reward_scale",1.0))!=1.0:result["reward_scale"]=float(args.reward_scale)
    return result


def _baseline_source_digest() -> str:
    """Refuse 'exact' resume after code changes in actor/critic/replay/runner.

    World-specific physical/PHY/MAC source is independently verified via
    OneHopWorldV365.export_state_dict().source_digest.
    """
    hasher = hashlib.sha256()
    for path in sorted(_THIS_DIR.glob('*.py')):
        hasher.update(path.name.encode('utf-8') + b'\0' + path.read_bytes())
    dependency=_THIS_DIR.parent/"scripts/eval_pool4000/narrow_inject_v421.py"
    hasher.update(dependency.name.encode()+b"\0"+dependency.read_bytes())
    return hasher.hexdigest()



def compute_v395_step_kpis(*, pre_battery, post_battery, retirement_writeoff,
                           violations, alive_after, pre_battery_comp=None,
                           post_battery_comp=None) -> Dict[str, torch.Tensor]:
    """Per-step physical use and safety proxy; never count reserve writeoff as consumption."""
    battery_drop = pre_battery - post_battery
    if pre_battery_comp is not None and post_battery_comp is not None:
        battery_drop = battery_drop + (post_battery_comp - pre_battery_comp)
    battery_drop = battery_drop.clamp_min(0.0)
    writeoff = retirement_writeoff.clamp_min(0.0)
    actual_use = (battery_drop - writeoff).clamp_min(0.0)
    return {
        "energy_j": actual_use.sum(-1),
        "battery_delta_j": battery_drop.sum(-1),
        "retirement_writeoff_j": writeoff.sum(-1),
        "collision": ((violations[:, 0] + violations[:, 1]) > 0).to(torch.float32),
        "out_of_bounds": (violations[:, 2] > 0).to(torch.float32),
        # D5-18: retain per-UAV / per-violation multiplicity, not merely
        # the binary env-step flags used by historical collision RATE.
        "collision_uav_events":(violations[:,0]+violations[:,1]).to(torch.float32),
        "oob_uav_events":violations[:,2].to(torch.float32),
        "alive_count": alive_after.to(torch.float32).sum(-1),
    }


# ---------------------------------------------------------------------------
# Strict IEEE-754 FP32 Enforcement & Device Resolution
# ---------------------------------------------------------------------------
def configure_strict_fp32() -> None:
    """Enforce strict IEEE-754 FP32 math (no TF32, no AMP/FP16)."""
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False


def resolve_device(device_str: str) -> torch.device:
    """Resolve 'cpu', 'cuda', or 'cuda:<idx>' with strict bounds checking."""
    if device_str == "cpu":
        return torch.device("cpu")
    if device_str == "cuda" or (device_str.startswith("cuda:") and device_str[5:].isdigit()):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested {device_str!r} but CUDA is not available.")
        dev = torch.device(device_str)
        idx = torch.cuda.current_device() if dev.index is None else dev.index
        if idx < 0 or idx >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {device_str!r} out of range (device_count={torch.cuda.device_count()})."
            )
        return torch.device(f"cuda:{idx}")
    raise ValueError(f"Unsupported device string: {device_str!r}")


def _atomic_torch_save(obj: Any, path: Path) -> None:
    """Write checkpoint atomically via unique temp file + fsync + replace."""
    import uuid
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as fh:
            torch.save(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        try:
            dfd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Zero-Sync Vectorized Synthetic Neighbor82 Environment (for --self-test)

__all__ = [name for name in globals() if not name.startswith("__")]
