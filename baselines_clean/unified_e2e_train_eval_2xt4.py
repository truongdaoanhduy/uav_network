#!/usr/bin/env python3
"""Unified End-to-End Kaggle 2xT4 Strict-FP32 Training & Vectorized Evaluation Runner.

Supports ALL 4 off-policy CTDE MARL algorithms:
  - Standard Baselines:
      * ``matd3``              -> CanonicalMATD3FP32
      * ``masac``              -> CanonicalMASACFP32
  - Accelerated High-Convergence (Q1/A*):
      * ``fast_matd3_simbav2`` -> FastMATD3SimbaV2FP32 (FastTD3 + SimbaV2 + C51)
      * ``flash_masac_dist``   -> FlashMASACDistFP32   (FlashSAC + C51/HL-Gauss + Radial-Tanh)

Resolves all runner gaps identified by Scout A & B:
  1. Exact Full Checkpoint Save & ``--resume-from`` (``T3-LIMIT-06``): saves and restores
     agent (weights, targets, optimizers, normalizers), replay buffer, Warp world (via
     ``world.export_state_dict()`` or ``world_arrays``) or synthetic env, adapter priors,
     ``step``, ``total_updates``, ``obs``, and all RNG states (``random``, ``numpy``,
     ``torch``, ``cuda``) with atomic ``.tmp -> .replace()`` writes.
  2. True Terminal Matured-PDR + AoI + Coverage + Energy + Collision Vectorized Eval
     (``T3-LIMIT-04``): runs with ``auto_reset=False`` and a configurable traffic-free
     TTL drain tail (``--eval-tail-silent-steps 12``) so terminal episode metrics are
     captured BEFORE any reset wipes them, with ZERO ``.item()`` inside the horizon loop.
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
from contextlib import nullcontext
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

from baselines_clean.world_device_bridge import WorldLearnerDeviceBridge

# Physical RF constants for Neighbor82 (V394 contract).
P_MIN_W: float = 0.025
P_MAX_W: float = 0.100
P_ACK_MAX_W: float = 0.100
ALIVE_OBS_INDEX: int = 9
NUM_AGENTS_DEFAULT: int = 6
DISC_DIM_DEFAULT: int = 8  # 0=SILENT, 1..6=UAV0..5, 7=GCS

ALL_ALGOS: Tuple[str, ...] = (
    "matd3",
    "masac",
    "fast_matd3_simbav2",
    "flash_masac_dist",
)
FULL_CKPT_SCHEMA: str = "V395_UNIFIED_E2E_FULL_SESSION"

# Immutable training contract: allow increasing --outer-steps and changing
# output paths, but do not silently resume a different numerical experiment.
_CHECKPOINT_CONFIG_KEYS = (
    "algo", "seed", "share_param", "num_envs", "replay_steps_per_env",
    "boundary_capacity", "batch_size", "utd", "warmup_outer_steps",
    "horizon", "obs_dim", "cont_dim", "disc_dim", "use_warp_world", "world_device",
    "reward_mode", "xy_geometry", "dist_loss", "strict_host_checks", "compile",
    "eval_envs", "eval_interval", "eval_horizon", "eval_tail_silent_steps",
    "matd3_pre_tanh_l2", "matd3_actor_feature_norm",
    "deterministic", "q1_preset", "use_layer_norm",
    "actor_head_bound_max", "critic_warmup_updates",
)

_CHECKPOINT_CONFIG_DEFAULTS: Dict[str, Any] = {
    "world_device": None,
    "deterministic": False,
    "q1_preset": "vanilla",
    "use_layer_norm": None,
    "actor_head_bound_max": None,
    "critic_warmup_updates": None,
}


def _checkpoint_config(args: argparse.Namespace, seed: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in _CHECKPOINT_CONFIG_KEYS:
        if key == "seed":
            out[key] = int(seed)
        elif key in _CHECKPOINT_CONFIG_DEFAULTS:
            out[key] = getattr(args, key, _CHECKPOINT_CONFIG_DEFAULTS[key])
        else:
            out[key] = getattr(args, key)
    return out


def _baseline_source_digest() -> str:
    """Refuse 'exact' resume after code changes in actor/critic/replay/runner.

    World-specific physical/PHY/MAC source is independently verified via
    OneHopWorldV365.export_state_dict().source_digest.
    """
    hasher = hashlib.sha256()
    for path in sorted(_THIS_DIR.glob('*.py')):
        hasher.update(path.name.encode('utf-8') + b'\0' + path.read_bytes())
    return hasher.hexdigest()



# ---------------------------------------------------------------------------
# Strict IEEE-754 FP32 Enforcement & Device Resolution
# ---------------------------------------------------------------------------
def configure_strict_fp32(deterministic: bool = False) -> None:
    """Enforce strict IEEE-754 FP32 math (no TF32, no AMP/FP16) and optional determinism."""
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        if deterministic:
            torch.backends.cudnn.deterministic = True
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)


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
    """Write checkpoint atomically via temporary file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, str(tmp))
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Zero-Sync Vectorized Synthetic Neighbor82 Environment (for --self-test)
# ---------------------------------------------------------------------------
class SyntheticNeighbor82Env:
    """Vectorized GPU/CPU Neighbor82-compatible environment with full metrics & state_dict.

    Tracks synthetic AoI, coverage, energy, collision, and matured GCS PDR (with a
    3-step delivery latency queue) so ``--self-test`` exercises the exact same
    terminal evaluation and exact-resume pathways as the Warp Neighbor82 world.
    """

    def __init__(
        self,
        num_envs: int,
        num_agents: int = NUM_AGENTS_DEFAULT,
        obs_dim: int = 90,
        cont_dim: int = 4,
        disc_dim: int = DISC_DIM_DEFAULT,
        horizon: int = 200,
        device: torch.device | str = "cpu",
        seed: int = 44,
    ) -> None:
        self.num_envs = int(num_envs)
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.cont_dim = int(cont_dim)
        self.disc_dim = int(disc_dim)
        self.horizon = int(horizon)
        self.device = torch.device(device)

        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(int(seed))

        self._pos = torch.zeros((self.num_envs, self.num_agents, 2), dtype=torch.float32, device=self.device)
        self._vel = torch.zeros((self.num_envs, self.num_agents, 2), dtype=torch.float32, device=self.device)
        self._battery = torch.ones((self.num_envs, self.num_agents), dtype=torch.float32, device=self.device)
        self._step_count = torch.zeros((self.num_envs,), dtype=torch.int32, device=self.device)
        self._obs_buf = torch.zeros(
            (self.num_envs, self.num_agents, self.obs_dim), dtype=torch.float32, device=self.device
        )
        self._overflow = torch.zeros((self.num_envs,), dtype=torch.uint8, device=self.device)

        # Synthetic mission metrics (AoI, coverage, energy, collisions, matured GCS PDR)
        self._aoi = torch.ones((self.num_envs,), dtype=torch.float32, device=self.device)
        self._coverage = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._cum_energy = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._cum_collisions = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._gcs_offered = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._gcs_received = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._inflight_q = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def reset(self, seed: Optional[int] = None) -> torch.Tensor:
        if seed is not None:
            self._gen.manual_seed(int(seed))
        self._pos.uniform_(-0.8, 0.8, generator=self._gen)
        self._vel.zero_()
        self._battery.fill_(1.0)
        self._step_count.zero_()
        self._overflow.zero_()
        self._aoi.fill_(1.0)
        self._coverage.zero_()
        self._cum_energy.zero_()
        self._cum_collisions.zero_()
        self._gcs_offered.zero_()
        self._gcs_received.zero_()
        self._inflight_q.zero_()
        return self._build_obs()

    @torch.no_grad()
    def state_dict(self) -> Dict[str, Any]:
        return {
            "schema": "V395_SYNTH_ENV_STATE",
            "dims": (self.num_envs, self.num_agents, self.obs_dim, self.cont_dim, self.disc_dim, self.horizon),
            "pos": self._pos.detach().cpu().clone(),
            "vel": self._vel.detach().cpu().clone(),
            "battery": self._battery.detach().cpu().clone(),
            "step_count": self._step_count.detach().cpu().clone(),
            "overflow": self._overflow.detach().cpu().clone(),
            "aoi": self._aoi.detach().cpu().clone(),
            "coverage": self._coverage.detach().cpu().clone(),
            "cum_energy": self._cum_energy.detach().cpu().clone(),
            "cum_collisions": self._cum_collisions.detach().cpu().clone(),
            "gcs_offered": self._gcs_offered.detach().cpu().clone(),
            "gcs_received": self._gcs_received.detach().cpu().clone(),
            "inflight_q": self._inflight_q.detach().cpu().clone(),
            "gen_state": self._gen.get_state().cpu().clone(),
        }

    @torch.no_grad()
    def load_state_dict(self, state: Dict[str, Any]) -> None:
        expected_dims = (
            self.num_envs,
            self.num_agents,
            self.obs_dim,
            self.cont_dim,
            self.disc_dim,
            self.horizon,
        )
        if state.get("schema") != "V395_SYNTH_ENV_STATE" or tuple(state.get("dims", ())) != expected_dims:
            raise ValueError("SyntheticNeighbor82Env checkpoint schema/dims mismatch.")
        self._pos.copy_(state["pos"].to(self.device))
        self._vel.copy_(state["vel"].to(self.device))
        self._battery.copy_(state["battery"].to(self.device))
        self._step_count.copy_(state["step_count"].to(self.device))
        self._overflow.copy_(state["overflow"].to(self.device))
        self._aoi.copy_(state["aoi"].to(self.device))
        self._coverage.copy_(state["coverage"].to(self.device))
        self._cum_energy.copy_(state["cum_energy"].to(self.device))
        self._cum_collisions.copy_(state["cum_collisions"].to(self.device))
        self._gcs_offered.copy_(state["gcs_offered"].to(self.device))
        self._gcs_received.copy_(state["gcs_received"].to(self.device))
        self._inflight_q.copy_(state["inflight_q"].to(self.device))
        gen_state = state["gen_state"]
        self._gen.set_state(gen_state.to(self.device) if self.device.type == "cuda" else gen_state.cpu())

    @torch.no_grad()
    def _build_obs(self) -> torch.Tensor:
        obs = self._obs_buf
        obs.zero_()
        alive = (self._battery > 0.0).to(torch.float32)

        obs[..., 0:2] = self._pos
        obs[..., 2:4] = self._vel
        obs[..., 4] = self._battery
        obs[..., 5] = (self._step_count.to(torch.float32) / float(max(1, self.horizon))).unsqueeze(-1)
        obs[..., ALIVE_OBS_INDEX] = alive

        mask = torch.zeros((self.num_envs, self.num_agents, self.disc_dim), dtype=torch.float32, device=self.device)
        mask[..., 0] = 1.0
        dist_sq = (self._pos.unsqueeze(2) - self._pos.unsqueeze(1)).square().sum(dim=-1)
        peer_ok = (dist_sq < 1.2) & (self._battery.unsqueeze(1) > 0.0)
        eye = torch.eye(self.num_agents, dtype=torch.bool, device=self.device).unsqueeze(0)
        peer_ok = peer_ok & (~eye) & (self._battery.unsqueeze(2) > 0.0)
        if self.disc_dim >= self.num_agents + 1:
            mask[..., 1 : self.num_agents + 1] = peer_ok.to(torch.float32)
        if self.disc_dim >= self.num_agents + 2:
            gcs_dist_sq = self._pos.square().sum(dim=-1)
            gcs_ok = (gcs_dist_sq < 1.0) & (self._battery > 0.0)
            mask[..., self.num_agents + 1] = gcs_ok.to(torch.float32)

        obs[..., -self.disc_dim :] = mask
        return obs.clone()

    @torch.no_grad()
    def step(
        self,
        cont_action: torch.Tensor,
        disc_action: torch.Tensor,
        *,
        auto_reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Branchless, zero-sync step with optional auto-reset (disabled during terminal eval)."""
        alive = self._battery > 0.0
        alive_f = alive.to(torch.float32)

        xy = cont_action[..., :2]
        xy_norm = torch.linalg.vector_norm(xy, dim=-1, keepdim=True).clamp_min(1.0)
        xy_proj = (xy / xy_norm) * alive_f.unsqueeze(-1)

        self._vel.mul_(0.85).add_(xy_proj, alpha=0.15)
        self._pos.add_(self._vel, alpha=0.10).clamp_(-1.0, 1.0)

        rf_norm = (cont_action[..., 2:].clamp(-1.0, 1.0) + 1.0) * 0.5
        rf_drain = rf_norm.mean(dim=-1) * 0.0025 if self.cont_dim > 2 else torch.zeros_like(alive_f)
        motion_drain = xy_proj.square().sum(dim=-1) * 0.002 + 0.001
        step_energy = ((motion_drain + rf_drain) * alive_f).sum(dim=-1)
        self._battery.sub_((motion_drain + rf_drain) * alive_f).clamp_(min=0.0)
        self._step_count.add_(1)

        # Pairwise collision check (distance < 0.05)
        dist_sq = (self._pos.unsqueeze(2) - self._pos.unsqueeze(1)).square().sum(dim=-1)
        eye = torch.eye(self.num_agents, dtype=torch.bool, device=self.device).unsqueeze(0)
        both_alive = alive.unsqueeze(2) & alive.unsqueeze(1) & (~eye)
        step_coll = ((dist_sq < 0.0025) & both_alive).any(dim=-1).any(dim=-1).to(torch.float32)

        # GCS offer & delayed delivery queue (simulates TTL maturation)
        gcs_in_range = (self._pos.square().sum(dim=-1) < 1.0) & alive
        gcs_tx = ((disc_action == (self.disc_dim - 1)) & alive).to(torch.float32)
        gcs_valid_tx = ((disc_action == (self.disc_dim - 1)) & gcs_in_range).to(torch.float32)
        peer_tx = (((disc_action >= 1) & (disc_action <= self.num_agents)) & alive).to(torch.float32)

        step_offered = gcs_tx.sum(dim=-1)
        matured_rx = self._inflight_q[:, 0].clone()
        self._inflight_q[:, :-1] = self._inflight_q[:, 1:].clone()
        self._inflight_q[:, -1] = gcs_valid_tx.sum(dim=-1)

        self._gcs_offered.add_(step_offered)
        self._gcs_received.add_(matured_rx)
        self._cum_energy.add_(step_energy)
        self._cum_collisions.add_(step_coll)

        proximity = (1.0 - self._pos.square().sum(dim=-1).sqrt().clamp(max=1.0)) * alive_f
        step_cov = proximity.mean(dim=-1)
        self._coverage = torch.maximum(self._coverage, step_cov)
        self._aoi = torch.where(matured_rx > 0.0, torch.ones_like(self._aoi), self._aoi + 1.0)

        reward = (
            0.25 * step_cov
            + 0.35 * gcs_valid_tx.mean(dim=-1)
            + 0.10 * peer_tx.mean(dim=-1)
            - 0.05 * (motion_drain + rf_drain).mean(dim=-1)
            - 0.10 * step_coll
        ).to(torch.float32)

        terminated_b = (self._battery <= 0.0).all(dim=-1)
        truncated_b = (self._step_count >= self.horizon) & (~terminated_b)
        done_b = terminated_b | truncated_b

        next_obs = self._build_obs()

        # Snapshot pre-reset terminal metrics BEFORE any auto-reset wipes them!
        term_pdr_offered = self._gcs_offered.clone()
        term_pdr_received = self._gcs_received.clone()
        term_aoi = self._aoi.clone()
        term_coverage = self._coverage.clone()
        term_energy = self._cum_energy.clone()
        term_collisions = self._cum_collisions.clone()

        if auto_reset:
            done_2d = done_b.view(self.num_envs, 1, 1)
            done_1d = done_b.view(self.num_envs, 1)
            fresh_pos = torch.empty_like(self._pos).uniform_(-0.8, 0.8, generator=self._gen)
            self._pos = torch.where(done_2d, fresh_pos, self._pos)
            self._vel = torch.where(done_2d, torch.zeros_like(self._vel), self._vel)
            self._battery = torch.where(done_1d, torch.ones_like(self._battery), self._battery)
            self._step_count = torch.where(done_b, torch.zeros_like(self._step_count), self._step_count)
            self._aoi = torch.where(done_b, torch.ones_like(self._aoi), self._aoi)
            self._coverage = torch.where(done_b, torch.zeros_like(self._coverage), self._coverage)
            self._cum_energy = torch.where(done_b, torch.zeros_like(self._cum_energy), self._cum_energy)
            self._cum_collisions = torch.where(done_b, torch.zeros_like(self._cum_collisions), self._cum_collisions)
            self._gcs_offered = torch.where(done_b, torch.zeros_like(self._gcs_offered), self._gcs_offered)
            self._gcs_received = torch.where(done_b, torch.zeros_like(self._gcs_received), self._gcs_received)
            self._inflight_q = torch.where(done_1d, torch.zeros_like(self._inflight_q), self._inflight_q)
            reset_obs = self._build_obs()
        else:
            reset_obs = next_obs

        info: Dict[str, torch.Tensor] = {
            "reset_obs": reset_obs,
            "alive_count": alive_f.sum(dim=-1),
            "gcs_tx_count": step_offered,
            "overflow": self._overflow,
            "aoi": term_aoi,
            "coverage": term_coverage,
            "energy_j": step_energy,
            "cum_energy_j": term_energy,
            "collision": step_coll,
            "cum_collisions": term_collisions,
            "gcs_offered": term_pdr_offered,
            "gcs_received": term_pdr_received,
        }
        return (
            next_obs,
            reward,
            terminated_b.to(torch.uint8),
            truncated_b.to(torch.uint8),
            done_b.to(torch.uint8),
            info,
        )


# ---------------------------------------------------------------------------
# Zero-Sync Warp-CUDA DLPack Adapter for OneHopWorldV365
# ---------------------------------------------------------------------------
class WarpOneHopZeroSyncAdapter:
    """Zero-copy, zero-sync Warp-CUDA <-> PyTorch DLPack adapter for ``OneHopWorldV365``.

    Fixes all Scout A & B bottlenecks:
      - ``strict_host_checks=False`` by default on CUDA (eliminates hidden ``bool(...).all()``).
      - Removes redundant ``obs_pre = self._read_obs()`` in ``_step_impl()`` by reading
        ``alive`` directly from device buffers (``radio_alive`` / ``battery``).
      - Caches all reflection (``inspect.signature``) and module imports in ``__init__``.
      - Supports ``auto_reset=False`` during vectorized terminal evaluation so per-episode
        PDR, AoI, coverage, energy, and collision counters stay intact until snapshot.
      - Implements ``state_dict()`` / ``load_state_dict()`` using ``world.export_state_dict()``
        (with fallback to ``one_hop_checkpoint_v383.world_arrays``) + adapter priors.
    """

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str = "cuda:0",
        seed: int = 44,
        horizon: int = 1000,
        learned_ack_power_v392: bool = False,
        compact_obs: bool = True,
        strict_host_checks: bool = False,
        reward_mode: str = "zhang_oracle_v392",
    ) -> None:
        import warp as wp
        from scripts.gpu.compact_actor_obs_v370 import compact_peer_distance_v370
        from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387
        from scripts.gpu.one_hop_energy_ledger_v386 import funded_idle_baseline_v386
        from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393
        from scripts.gpu.one_hop_world_v365 import (
            hop_observation95_v365,
            make_one_hop_world_v365,
        )

        self.wp = wp
        self.device = resolve_device(str(device))
        self.num_envs = int(num_envs)
        self.num_agents = NUM_AGENTS_DEFAULT
        self.disc_dim = DISC_DIM_DEFAULT
        self.horizon = int(horizon)
        self.learned_ack_power_v392 = bool(learned_ack_power_v392)
        self.cont_dim = 5 if self.learned_ack_power_v392 else 4
        self.compact_obs = bool(compact_obs)
        self.strict_host_checks = bool(strict_host_checks)
        self.reward_mode = str(reward_mode)

        # Cached helper functions (zero per-step imports)
        self._hop_obs_fn = hop_observation95_v365
        self._compact_obs_fn = compact_peer_distance_v370
        self._gcs_gain_fn = gcs_information_gain_v387
        self._idle_baseline_fn = funded_idle_baseline_v386
        self._compose_reward_fn = compose_information_reward_v393

        # Cached signature checks (zero per-step inspect.signature calls)
        self._hop_obs_accepts_strict = "strict_host_checks" in inspect.signature(hop_observation95_v365).parameters

        if self.device.type == "cuda":
            # Warp 1.18 lazily initializes its CUDA runtime; converting the
            # Torch stream before wp.init() dereferences a None runtime.
            wp.init()
            torch.cuda.set_device(self.device)
            self._wp_stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        else:
            self._wp_stream = None

        with self._warp_scope():
            self.world = make_one_hop_world_v365(
                envs=self.num_envs,
                seed=int(seed),
                device=str(self.device),
                hello_frame_bytes=82,
                neighbor82_v377=True,
                learned_ack_power_v392=self.learned_ack_power_v392,
                horizon=self.horizon,
            )

        self._step_accepts_strict = "strict" in inspect.signature(self.world.step_radio_power).parameters
        self._ack_accepts_strict = (
            hasattr(self.world, "set_ack_power_v392")
            and "strict" in inspect.signature(self.world.set_ack_power_v392).parameters
        )

        self._init_power_w = 0.1
        self.prior_hello = torch.full(
            (self.num_envs, self.num_agents), self._init_power_w, dtype=torch.float32, device=self.device
        )
        self.prior_data = torch.full(
            (self.num_envs, self.num_agents), self._init_power_w, dtype=torch.float32, device=self.device
        )
        self.prior_ack = (
            torch.full((self.num_envs, self.num_agents), self._init_power_w, dtype=torch.float32, device=self.device)
            if self.learned_ack_power_v392
            else None
        )
        self._obs_dim: Optional[int] = None
        self._prev_retry = wp.to_torch(self.world.network.data["stats_retry"]).clone().to(torch.float32)

    def _warp_scope(self):
        if self._wp_stream is None:
            return nullcontext()
        stream = self.wp.stream_from_torch(torch.cuda.current_stream(self.device))
        return self.wp.ScopedStream(stream, sync_enter=False, sync_exit=False)

    def _use_strict(self) -> bool:
        return bool(self.strict_host_checks)

    @staticmethod
    def _norm_to_watts(x: torch.Tensor, p_max: float = P_MAX_W) -> torch.Tensor:
        return P_MIN_W + (x.clamp(-1.0, 1.0) + 1.0) * (0.5 * (p_max - P_MIN_W))

    @torch.no_grad()
    def _read_alive_direct(self) -> torch.Tensor:
        """Read (E, N) bool alive mask directly from GPU buffers without calling _read_obs()."""
        net_data = self.world.network.data
        if "radio_alive" in net_data:
            return (self.wp.to_torch(net_data["radio_alive"])[:, : self.num_agents] != 0)
        bufs = self.world.buffers
        if "battery" in bufs:
            return (self.wp.to_torch(bufs["battery"])[:, : self.num_agents] > 0.0)
        return self._read_obs()[..., ALIVE_OBS_INDEX] > 0.5

    @torch.no_grad()
    def _read_obs(self) -> torch.Tensor:
        kwargs: Dict[str, Any] = {
            "max_power_w": P_MAX_W,
            "learner_device": str(self.device),
            "prior_ack": self.prior_ack,
        }
        if self._hop_obs_accepts_strict:
            kwargs["strict_host_checks"] = self._use_strict()
        obs = self._hop_obs_fn(self.world, self.prior_hello, self.prior_data, **kwargs)
        if self.compact_obs and obs.shape[-1] >= 95:
            obs = self._compact_obs_fn(obs, strict=self._use_strict())
        self._obs_dim = int(obs.shape[-1])
        return obs.contiguous()

    @property
    def obs_dim(self) -> int:
        if self._obs_dim is None:
            _ = self._read_obs()
        return int(self._obs_dim)

    @torch.no_grad()
    def reset(self, seed: Optional[int] = None) -> torch.Tensor:
        if seed is not None and hasattr(self.world, "reset"):
            with self._warp_scope():
                self.world.reset()
        self.prior_hello.fill_(self._init_power_w)
        self.prior_data.fill_(self._init_power_w)
        if self.prior_ack is not None:
            self.prior_ack.fill_(self._init_power_w)
        self._prev_retry = self.wp.to_torch(self.world.network.data["stats_retry"]).clone().to(torch.float32)
        return self._read_obs()

    @torch.no_grad()
    def state_dict(self) -> Dict[str, Any]:
        """Export complete Warp world + adapter prior state for exact resume (T3-LIMIT-06)."""
        with self._warp_scope():
            if hasattr(self.world, "export_state_dict"):
                world_state = {"mode": "export_state_dict", "data": self.world.export_state_dict()}
            else:
                from scripts.gpu.one_hop_checkpoint_v383 import world_arrays

                world_state = {
                    "mode": "world_arrays",
                    "data": {
                        k: self.wp.to_torch(v).detach().cpu().clone()
                        for k, v in world_arrays(self.world).items()
                    },
                }
        return {
            "schema": "V395_WARP_ADAPTER_STATE",
            "num_envs": self.num_envs,
            "learned_ack_power_v392": self.learned_ack_power_v392,
            "world_state": world_state,
            "prior_hello": self.prior_hello.detach().cpu().clone(),
            "prior_data": self.prior_data.detach().cpu().clone(),
            "prior_ack": self.prior_ack.detach().cpu().clone() if self.prior_ack is not None else None,
            "prev_retry": self._prev_retry.detach().cpu().clone(),
        }

    @torch.no_grad()
    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore complete Warp world + adapter prior state (fail-closed)."""
        if state.get("schema") != "V395_WARP_ADAPTER_STATE":
            raise ValueError("WarpOneHopZeroSyncAdapter checkpoint schema mismatch.")
        if int(state.get("num_envs", -1)) != self.num_envs:
            raise ValueError("WarpOneHopZeroSyncAdapter num_envs mismatch.")

        ws = state["world_state"]
        with self._warp_scope():
            if ws["mode"] == "export_state_dict" and hasattr(self.world, "load_state_dict"):
                self.world.load_state_dict(ws["data"])
            else:
                from scripts.gpu.one_hop_checkpoint_v383 import world_arrays

                dst_map = world_arrays(self.world)
                src_map = ws["data"]
                if set(src_map.keys()) != set(dst_map.keys()):
                    raise ValueError("Warp world_arrays keys mismatch on resume.")
                for k, dst_wp in dst_map.items():
                    src_t = src_map[k].to(device=self.device).contiguous()
                    self.wp.copy(dst_wp, self.wp.from_torch(src_t))

        self.prior_hello.copy_(state["prior_hello"].to(self.device))
        self.prior_data.copy_(state["prior_data"].to(self.device))
        if self.prior_ack is not None and state.get("prior_ack") is not None:
            self.prior_ack.copy_(state["prior_ack"].to(self.device))
        self._prev_retry.copy_(state["prev_retry"].to(self.device))

    @torch.no_grad()
    def step(
        self,
        cont_action: torch.Tensor,
        disc_action: torch.Tensor,
        *,
        auto_reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        with self._warp_scope():
            return self._step_impl(cont_action, disc_action, auto_reset=auto_reset)

    @torch.no_grad()
    def _step_impl(
        self,
        cont_action: torch.Tensor,
        disc_action: torch.Tensor,
        *,
        auto_reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        wp = self.wp
        strict = self._use_strict()

        # Direct device alive read (eliminates redundant _read_obs() call!)
        alive = self._read_alive_direct()

        exec_cont = cont_action.detach().to(device=self.device, dtype=torch.float32).contiguous()
        chosen_i32 = disc_action.detach().to(device=self.device, dtype=torch.int32).contiguous()

        h_w = torch.where(
            alive, self._norm_to_watts(exec_cont[..., 2], P_MAX_W), torch.full_like(self.prior_hello, P_MIN_W)
        )
        d_w = torch.where(
            alive, self._norm_to_watts(exec_cont[..., 3], P_MAX_W), torch.full_like(self.prior_data, P_MIN_W)
        )

        if self.learned_ack_power_v392 and self.prior_ack is not None:
            a_w = torch.where(
                alive,
                self._norm_to_watts(exec_cont[..., 4], P_ACK_MAX_W),
                torch.full_like(self.prior_ack, P_MIN_W),
            )
            if self._ack_accepts_strict:
                self.world.set_ack_power_v392(a_w.contiguous(), strict=strict)
            else:
                self.world.set_ack_power_v392(a_w.contiguous())
        else:
            a_w = None

        # True flight + radio energy is measured by the funded battery ledger.
        # The previous V395 report mislabeled radio-only joules as total energy.
        battery_pre_step = wp.to_torch(self.world.buffers["battery"])[:, :self.num_agents].to(torch.float32).clone()
        xy_wp = wp.from_torch(exec_cont[..., :2].contiguous())
        dst_wp = wp.from_torch(chosen_i32)

        if self._step_accepts_strict:
            self.world.step_radio_power(xy_wp, dst_wp, h_w.contiguous(), d_w.contiguous(), strict=strict)
        else:
            self.world.step_radio_power(xy_wp, dst_wp, h_w.contiguous(), d_w.contiguous())

        bufs = self.world.buffers
        net_data = self.world.network.data

        mission_reward = wp.to_torch(bufs["reward"]).to(dtype=torch.float32).clone()
        gain = self._gcs_gain_fn(self.world)
        radio_j = wp.to_torch(bufs["step_radio_energy_j"])[:, : self.num_agents].to(torch.float32).sum(-1)
        idle_exemption = self._idle_baseline_fn(
            self.world, alive, float(self.world.params.radio_idle_power_w_v345)
        )
        retry_now = wp.to_torch(net_data["stats_retry"]).to(torch.float32).clone()
        retry_delta = (retry_now - self._prev_retry).clamp_min(0.0)
        oracle_cognitive = wp.to_torch(bufs["v288_cognitive_bonus"]).to(torch.float32).clone()
        oracle_discovery = wp.to_torch(bufs["v288_discovery_bonus"]).to(torch.float32).clone()
        failed_t = wp.to_torch(bufs["failed"])

        reward = self._compose_reward_fn(
            mission=mission_reward,
            oracle_cognitive=oracle_cognitive,
            oracle_discovery=oracle_discovery,
            gcs_information_gain=gain,
            peer_information_gain=torch.zeros_like(gain),
            radio_energy_j=radio_j,
            mac_retry_timeouts=retry_delta,
            failed=failed_t,
            radio_idle_baseline_j=idle_exemption,
            mode=self.reward_mode,
            strict_idle_validation=strict,
        )
        terminated = wp.to_torch(bufs["terminated"]).to(dtype=torch.uint8).clone()
        truncated = wp.to_torch(bufs["truncated"]).to(dtype=torch.uint8).clone()
        done = wp.to_torch(bufs["done"]).to(dtype=torch.uint8).clone()
        overflow = wp.to_torch(net_data["overflow"]).to(dtype=torch.uint8).clone()

        # Pre-reset terminal telemetry captured on GPU (zero host syncs)
        gcs_offered = (
            wp.to_torch(net_data["pdr_gcs_offered"]).to(torch.float32).clone()
            if "pdr_gcs_offered" in net_data
            else torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        )
        gcs_received = (
            wp.to_torch(net_data["pdr_gcs_received"]).to(torch.float32).clone()
            if "pdr_gcs_received" in net_data
            else torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        )
        # Real, named mission metrics: never use belief mass U as age in seconds.
        # GCS coverage follows one_hop_episode_metrics_v383 (GCS TP / truth).
        true_targets = wp.to_torch(bufs["truth"]).to(torch.bool)
        known_true = wp.to_torch(bufs["gcs_tp"]).to(torch.bool)
        total_targets = true_targets.sum(dim=-1).to(torch.float32)
        cov_t = torch.where(
            total_targets > 0.0,
            (true_targets & known_true).sum(dim=-1).to(torch.float32) / total_targets.clamp_min(1.0),
            torch.zeros_like(total_targets),
        )
        # This is BLACKOUT freshness age (steps), *not* generic GCS AoI.
        aoi_t = wp.to_torch(bufs["blackout_aoi_steps"]).to(torch.float32).mean(dim=-1)
        battery_post_step = wp.to_torch(bufs["battery"])[:, :self.num_agents].to(torch.float32)
        total_energy_j = torch.clamp(battery_pre_step - battery_post_step, min=0.0).sum(dim=-1)
        # Simulator reports unsafe geometry flags, not an actual impact trace.
        # Pair physical proximity/obstacle flags are a *collision-risk proxy*.
        safety_bits = wp.to_torch(bufs["safety_reason"]).to(torch.int32)
        coll_t = ((safety_bits & 7) != 0).to(torch.float32)

        self.prior_hello.copy_(h_w)
        self.prior_data.copy_(d_w)
        if a_w is not None and self.prior_ack is not None:
            self.prior_ack.copy_(a_w)
        next_obs = self._read_obs()

        if auto_reset:
            if hasattr(self.world, "auto_reset_gpu"):
                self.world.auto_reset_gpu()
            else:
                self.world._reset_with_device_mask(bufs["done"])

            done_mask = done.bool().unsqueeze(-1)
            self._prev_retry = torch.where(done.bool(), torch.zeros_like(retry_now), retry_now)
            self.prior_hello = torch.where(
                done_mask, torch.full_like(self.prior_hello, self._init_power_w), self.prior_hello
            )
            self.prior_data = torch.where(
                done_mask, torch.full_like(self.prior_data, self._init_power_w), self.prior_data
            )
            if self.prior_ack is not None:
                self.prior_ack = torch.where(
                    done_mask, torch.full_like(self.prior_ack, self._init_power_w), self.prior_ack
                )
            if self.device.type == "cuda" or bool(done.detach().numpy().any()):
                reset_obs = self._read_obs()
            else:
                reset_obs = next_obs
        else:
            self._prev_retry = retry_now
            reset_obs = next_obs

        gcs_tx = ((chosen_i32 == (self.disc_dim - 1)) & alive).to(torch.float32).sum(dim=-1)
        info: Dict[str, torch.Tensor] = {
            "reset_obs": reset_obs,
            "alive_count": alive.to(torch.float32).sum(dim=-1),
            "gcs_tx_count": gcs_tx,
            "overflow": overflow,
            "aoi": aoi_t,
            "coverage": cov_t,
            "energy_j": total_energy_j,
            "radio_energy_j": radio_j,
            "avoidable_radio_j": torch.clamp(radio_j - idle_exemption, min=0.0),
            "collision": coll_t,
            "mac_retry_timeouts": retry_delta,
            "gcs_offered": gcs_offered,
            "gcs_received": gcs_received,
            "gcs_information_gain": gain,
            "reward_mission": mission_reward,
        }
        return next_obs, reward, terminated, truncated, done, info


# ---------------------------------------------------------------------------
# Builders for Replay & All 4 Algorithms (Deterministic Seeding)
# ---------------------------------------------------------------------------
def build_replay_buffer(
    num_envs: int,
    steps_per_env: int,
    num_agents: int,
    obs_dim: int,
    cont_dim: int,
    disc_dim: int,
    device: torch.device,
    boundary_capacity: int = 32768,
) -> Any:
    from baselines_clean.gpu_ring_replay_1m_fp32 import GpuRingReplayFP32

    return GpuRingReplayFP32(
        num_envs=num_envs,
        time_capacity=steps_per_env,
        num_agents=num_agents,
        obs_dim=obs_dim,
        cont_dim=cont_dim,
        disc_dim=disc_dim,
        boundary_capacity=max(int(num_envs), int(boundary_capacity)),
        device=device,
    )


def validate_preset_options(algo, preset, l2, feature_norm, layer_norm, head_bound, warmup):
    allowed = {
        "matd3": ("vanilla", "q1_layernorm"),
        "masac": ("vanilla", "q1_layernorm"),
        "fast_matd3_simbav2": ("vanilla", "v399_stable"),
        "flash_masac_dist": ("vanilla",),
    }
    if algo not in allowed or preset not in allowed[algo]:
        migration = ("; historical Fast q1_layernorm alias: use vanilla + "
                     "--actor-head-bound-max 2.5") if algo == "fast_matd3_simbav2" else ""
        raise ValueError(f"Unsupported preset {preset!r} for {algo!r}{migration}")
    if l2 is not None and (not math.isfinite(l2) or l2 < 0):
        raise ValueError("MATD3 pre-tanh L2 must be finite and nonnegative")
    if algo != "matd3" and l2 not in (None, 0.0):
        raise ValueError("pre-tanh L2 is supported only for matd3")
    if not isinstance(feature_norm, bool) or (algo != "matd3" and feature_norm):
        raise ValueError("actor feature norm is a bool supported only for matd3")
    if layer_norm is not None and not isinstance(layer_norm, bool):
        raise ValueError("use_layer_norm must be bool or None")
    if layer_norm is not None and algo not in ("matd3", "masac"):
        raise ValueError("use_layer_norm is supported only for Canonical MATD3/MASAC")
    if head_bound is not None:
        if not math.isfinite(head_bound) or head_bound < 0:
            raise ValueError("actor_head_bound_max must be finite and nonnegative")
        if algo != "fast_matd3_simbav2":
            raise ValueError("actor_head_bound_max is supported only for FastMATD3SimbaV2")
    if warmup is not None and (isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0):
        raise ValueError("critic_warmup_updates must be a nonnegative int")


def build_agent(
    algo: str,
    share_param: bool,
    num_agents: int,
    obs_dim: int,
    cont_dim: int,
    disc_dim: int,
    device: torch.device,
    seed: int,
    *,
    num_envs: int = 1024,
    dist_loss: str = "c51",
    xy_geometry: str = "radial_disk",
    matd3_pre_tanh_l2: Optional[float] = None,
    matd3_actor_feature_norm: bool = False,
    deterministic: bool = False,
    q1_preset: str = "vanilla",
    use_layer_norm: Optional[bool] = None,
    actor_head_bound_max: Optional[float] = None,
    critic_warmup_updates: Optional[int] = None,
) -> Any:
    """Instantiate any of the 4 supported algorithms with isolated deterministic seeding."""
    algo_l = algo.lower()
    validate_preset_options(algo_l, q1_preset, matd3_pre_tanh_l2,
                            matd3_actor_feature_norm, use_layer_norm,
                            actor_head_bound_max, critic_warmup_updates)

    fork_devices = [device.index] if device.type == "cuda" and device.index is not None else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed(int(seed))

        common = dict(
            num_agents=num_agents,
            obs_dim=obs_dim,
            cont_dim=cont_dim,
            disc_dim=disc_dim,
            share_param=share_param,
            device=device,
            p_min_w=P_MIN_W,
            p_max_w=P_MAX_W,
            power_cap_w=P_MAX_W,
        )

        if algo_l == "matd3":
            from dataclasses import fields as _dc_fields
            from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32, MATD3Config

            cfg_fields = {f.name for f in _dc_fields(MATD3Config)}
            extra: Dict[str, Any] = {
                "actor_feature_norm": matd3_actor_feature_norm,
            }
            if matd3_pre_tanh_l2 is not None:
                extra["pre_tanh_l2_weight"] = float(matd3_pre_tanh_l2)
            if "num_envs" in cfg_fields:
                extra["num_envs"] = int(num_envs)
            if "preset" in cfg_fields and q1_preset == "q1_layernorm":
                extra["preset"] = "q1_layernorm"
            if "use_layer_norm" in cfg_fields and use_layer_norm is not None:
                extra["use_layer_norm"] = use_layer_norm
            if "critic_warmup_updates" in cfg_fields and critic_warmup_updates is not None:
                extra["critic_warmup_updates"] = int(critic_warmup_updates)
            return CanonicalMATD3FP32(**extra, **common)

        if algo_l == "masac":
            from dataclasses import fields as _dc_fields
            from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32, MASACConfig

            cfg_fields = {f.name for f in _dc_fields(MASACConfig)}
            extra = {"xy_geometry": xy_geometry}
            if "num_envs" in cfg_fields:
                extra["num_envs"] = int(num_envs)
            if "preset" in cfg_fields and q1_preset == "q1_layernorm":
                extra["preset"] = "q1_layernorm"
            if "use_layer_norm" in cfg_fields and use_layer_norm is not None:
                extra["use_layer_norm"] = use_layer_norm
            if "critic_warmup_updates" in cfg_fields and critic_warmup_updates is not None:
                extra["critic_warmup_updates"] = int(critic_warmup_updates)
            return CanonicalMASACFP32(**extra, **common)

        if algo_l == "fast_matd3_simbav2":
            from baselines_clean.fast_matd3_simbav2_fp32 import FastMATD3SimbaV2FP32

            extra = {
                "num_envs": num_envs,
                "preset": "v399_stable" if q1_preset == "v399_stable" else "vanilla",
            }
            if deterministic:
                extra["deterministic_c51"] = True
            if actor_head_bound_max is not None:
                extra["actor_head_bound_max"] = float(actor_head_bound_max)
            if critic_warmup_updates is not None:
                extra["critic_warmup_updates"] = int(critic_warmup_updates)
            return FastMATD3SimbaV2FP32(**extra, **common)

        if algo_l == "flash_masac_dist":
            from baselines_clean.flash_masac_dist_fp32 import FlashMASACDistFP32

            return FlashMASACDistFP32(
                num_envs=num_envs,
                dist_loss=dist_loss,
                xy_geometry=xy_geometry,
                deterministic_c51=bool(deterministic),
                critic_warmup_updates=0 if critic_warmup_updates is None else critic_warmup_updates,
                **common,
            )
        raise ValueError(f"Unsupported --algo {algo!r}; expected one of {ALL_ALGOS}")


@torch.no_grad()
def sample_uniform_warmup_actions(
    obs: torch.Tensor,
    adapter: Any,
    disc_dim: int,
    *,
    xy_geometry: str = "box",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Zero-sync warmup with the same XY support as the selected policy.

    Uniform area in unit disk for radial mode; independent uniform [-1,1]
    for power heads, and uniform valid discrete action via masked Gumbel.
    """
    bsz, n_ag, _ = obs.shape
    device = obs.device
    alive = adapter.get_alive_mask(obs)

    raw_cont = torch.empty((bsz, n_ag, adapter.cont_dim), dtype=torch.float32, device=device).uniform_(-1.0, 1.0)
    if xy_geometry == "radial_disk" and adapter.cont_dim >= 2:
        shape = (bsz, n_ag, 1)
        r = torch.rand(shape, dtype=torch.float32, device=device).sqrt()
        theta = torch.rand(shape, dtype=torch.float32, device=device) * (2.0 * math.pi)
        raw_cont[..., :2] = torch.cat((r * torch.cos(theta), r * torch.sin(theta)), dim=-1)
    elif xy_geometry != "box":
        raise ValueError(f"Unsupported warmup XY geometry: {xy_geometry!r}")
    act_cont = adapter.apply_continuous(raw_cont, alive)

    if disc_dim <= 0:
        return act_cont, None

    valid_disc = adapter.get_valid_disc_mask(obs, alive)
    # Branchless uniform draw over valid slots via Gumbel-max on 0/-inf logits
    u = torch.rand((bsz, n_ag, disc_dim), dtype=torch.float32, device=device).clamp_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    scores = gumbel.masked_fill(~valid_disc, -1e9)
    disc_idx = scores.argmax(dim=-1)
    silent = torch.full_like(disc_idx, adapter.silent_idx)
    disc_idx = torch.where(alive, disc_idx, silent).to(dtype=torch.uint8)
    return act_cont, disc_idx


def agent_act(agent: Any, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Zero-sync action call returning ``(cont_f32, disc_u8_or_None)``."""
    cont, disc = agent.act(obs, explore=not deterministic)
    return cont, (disc.to(torch.uint8) if disc is not None else None)


def extract_actor_weights_cpu(agent: Any) -> Dict[str, Any]:
    """Extract actor + obs_norm parameters to CPU for async GPU 1 eval."""
    if hasattr(agent, "actor_state_dict_cpu"):
        return agent.actor_state_dict_cpu()
    if hasattr(agent, "actor") and isinstance(agent.actor, nn.Module):
        return {k: v.detach().to("cpu", copy=True) for k, v in agent.actor.state_dict().items()}
    return {k: v.detach().to("cpu", copy=True) for k, v in agent.state_dict().items()}


def load_actor_weights(agent: Any, sd_cpu: Dict[str, Any], device: torch.device) -> None:
    """Load actor + obs_norm parameters onto target eval device."""
    if hasattr(agent, "load_actor_state_dict"):
        agent.load_actor_state_dict(sd_cpu)
        return
    sd_dev = {k: v.to(device=device, non_blocking=True) for k, v in sd_cpu.items()}
    if hasattr(agent, "actor") and isinstance(agent.actor, nn.Module):
        agent.actor.load_state_dict(sd_dev, strict=True)
    else:
        agent.load_state_dict(sd_dev, strict=True)


# ---------------------------------------------------------------------------
# Full Session Checkpointing & Exact Resume (T3-LIMIT-06)
# ---------------------------------------------------------------------------
def save_full_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    agent: Any,
    replay: Any,
    env: Any,
    obs: torch.Tensor,
    step: int,
    total_updates: int,
    seed: int,
    device: torch.device,
    last_eval: Optional[Dict[str, float]],
    best_eval_return: float,
) -> None:
    """Atomically save complete resumable training session (agent, replay, env, obs, RNGs)."""
    from baselines_clean.checkpoint_contract_fp32 import require_production_agent
    require_production_agent(agent)
    rng_states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    agent_state = {
        "config": asdict(agent.cfg),
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in agent.state_dict().items()},
        "actor_opt": agent.actor_opt.state_dict(),
        "critic_opt": agent.critic_opt.state_dict(),
        "update_steps": int(agent.update_steps),
    }
    payload = {
        "schema": FULL_CKPT_SCHEMA,
        "experiment_contract": _checkpoint_config(args, seed),
        "baseline_source_sha256": _baseline_source_digest(),
        "algo": args.algo,
        "seed": int(seed),
        "share_param": bool(args.share_param),
        "num_envs": int(args.num_envs),
        "replay_steps_per_env": int(args.replay_steps_per_env),
        "obs_dim": int(env.obs_dim),
        "cont_dim": int(args.cont_dim),
        "disc_dim": int(args.disc_dim),
        "step": int(step),
        "total_updates": int(total_updates),
        "last_eval": last_eval,
        "best_eval_return": float(best_eval_return),
        "obs": obs.detach().cpu().clone(),
        "agent_state": agent_state,
        "replay_state": replay.state_dict(),
        "env_state": env.state_dict(),
        "rng_states": rng_states,
    }
    _atomic_torch_save(payload, path)


def load_full_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    agent: Any,
    replay: Any,
    env: Any,
    device: torch.device,
) -> Tuple[torch.Tensor, int, int, Optional[Dict[str, float]], float]:
    """Restore complete training session (agent, replay, env, obs, RNGs) fail-closed."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if ckpt.get("schema") != FULL_CKPT_SCHEMA:
        raise ValueError(f"Unsupported resume checkpoint schema: {ckpt.get('schema')!r}")
    if ckpt.get("algo") != args.algo:
        raise ValueError(f"Resume algo mismatch: checkpoint={ckpt.get('algo')!r}, cli={args.algo!r}")
    expected = _checkpoint_config(args, int(args.seed))
    saved_contract = ckpt.get("experiment_contract")
    if saved_contract != expected:
        wrong = [k for k in _CHECKPOINT_CONFIG_KEYS
                 if not isinstance(saved_contract, dict)
                 or saved_contract.get(k) != expected[k]]
        raise ValueError(f"Resume experiment contract mismatch: {wrong}; refuse incompatible state")
    if ckpt.get("baseline_source_sha256") != _baseline_source_digest():
        raise ValueError("Resume baseline source SHA256 mismatch; cannot claim bit-exact code parity")

    ag_st = ckpt["agent_state"]
    from baselines_clean.checkpoint_contract_fp32 import validate_native_checkpoint
    validate_native_checkpoint(agent, ag_st)
    sd = {k: v.to(device=device) for k, v in ag_st["model_state_dict"].items()}
    if hasattr(agent, "rew_norm") and "rew_norm.G_r" in sd and sd["rew_norm.G_r"].shape != agent.rew_norm.G_r.shape:
        agent.rew_norm.G_r = torch.zeros_like(sd["rew_norm.G_r"], device=device)
        agent.rew_norm.num_envs = int(sd["rew_norm.G_r"].shape[0])
    if hasattr(agent, "env_noise_scales") and "env_noise_scales" in sd and sd["env_noise_scales"].shape != agent.env_noise_scales.shape:
        agent.env_noise_scales = torch.zeros_like(sd["env_noise_scales"], device=device)
    agent.load_state_dict(sd)
    agent.actor_opt.load_state_dict(ag_st["actor_opt"])
    agent.critic_opt.load_state_dict(ag_st["critic_opt"])
    agent.update_steps = int(ag_st.get("update_steps", 0))

    replay.load_state_dict(ckpt["replay_state"])
    env.load_state_dict(ckpt["env_state"])

    obs = ckpt["obs"].to(device=device, dtype=torch.float32).contiguous()
    step = int(ckpt["step"])
    total_updates = int(ckpt["total_updates"])
    last_eval = ckpt.get("last_eval", None)
    best_eval_return = float(ckpt.get("best_eval_return", -float("inf")))

    rng = ckpt["rng_states"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"])
    if device.type == "cuda" and rng.get("torch_cuda") is not None:
        torch.cuda.set_rng_state(rng["torch_cuda"], device=device)

    return obs, step, total_updates, last_eval, best_eval_return


# ---------------------------------------------------------------------------
# True Terminal Matured-PDR + AoI + Coverage + Energy + Collision Eval (T3-LIMIT-04)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_vectorized(
    agent: Any,
    eval_env: Any,
    horizon: int,
    seed: int = 10_000,
    eval_tail_silent_steps: int = 12,
) -> Dict[str, float]:
    """Vectorized terminal evaluation with ZERO ``.item()`` inside the horizon loop.

    Runs with ``auto_reset=False`` so early-terminating environments freeze their
    terminal state (PDR cohorts, AoI, coverage, energy, collisions) instead of being
    wiped by ``auto_reset_gpu()``. During the final ``eval_tail_silent_steps`` steps,
    discrete routing is forced to ``SILENT (0)`` so offered GCS packets mature past TTL.
    """
    t0 = time.perf_counter()
    obs = eval_env.reset(seed=seed)
    device = obs.device
    num_envs = obs.shape[0]
    horizon_i = int(horizon)
    tail_steps = max(0, min(int(eval_tail_silent_steps), max(0, horizon_i - 1)))
    offer_cutoff = horizon_i - tail_steps

    # GPU-resident accumulators (0 host syncs inside horizon loop)
    active_ep = torch.ones((num_envs,), dtype=torch.bool, device=device)
    ep_return = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_length = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_alive_uavs = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_gcs_tx = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_terminated = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_energy = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_collisions = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_aoi_sum = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_cov_final = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_gcs_offered_final = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_gcs_received_final = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    overflow_any = torch.zeros((), dtype=torch.float32, device=device)

    for t in range(horizon_i):
        cont, disc = agent_act(agent, obs, deterministic=True)
        # Freeze actions on already-finished envs & apply traffic-free TTL tail
        if disc is not None:
            if t >= offer_cutoff:
                disc = torch.zeros_like(disc)
            else:
                disc = torch.where(active_ep.unsqueeze(-1), disc, torch.zeros_like(disc))
        cont = torch.where(active_ep.view(num_envs, 1, 1), cont, torch.zeros_like(cont))

        _, reward, terminated, _truncated, done, info = eval_env.step(cont, disc, auto_reset=False)
        active_f = active_ep.to(torch.float32)

        ep_return.add_(reward * active_f)
        ep_length.add_(active_f)
        ep_alive_uavs.add_(info["alive_count"] * active_f)
        ep_gcs_tx.add_(info["gcs_tx_count"] * active_f)
        ep_terminated.add_(terminated.to(torch.float32) * active_f)
        ep_energy.add_(info["energy_j"] * active_f)
        ep_collisions.add_(info["collision"] * active_f)
        ep_aoi_sum.add_(info["aoi"] * active_f)
        ep_cov_final = torch.where(active_ep, info["coverage"], ep_cov_final)
        ep_gcs_offered_final = torch.where(active_ep, info["gcs_offered"], ep_gcs_offered_final)
        ep_gcs_received_final = torch.where(active_ep, info["gcs_received"], ep_gcs_received_final)
        overflow_any = torch.maximum(overflow_any, (info["overflow"] != 0).any().to(torch.float32))

        active_ep = active_ep & (~done.bool())
        obs = info["reset_obs"]

    # SINGLE batched GPU->CPU sync for all scalar eval metrics
    total_offered = ep_gcs_offered_final.sum()
    total_received = ep_gcs_received_final.sum()
    synth_pdr_pct = torch.where(
        total_offered > 0.0,
        100.0 * total_received / total_offered.clamp_min(1.0),
        torch.zeros_like(total_offered),
    )

    summary_gpu = torch.stack(
        [
            ep_return.mean(),
            ep_return.std(unbiased=False),
            ep_length.mean(),
            (ep_alive_uavs / ep_length.clamp_min(1.0)).mean(),
            ep_gcs_tx.mean(),
            ep_terminated.mean(),
            (ep_aoi_sum / ep_length.clamp_min(1.0)).mean(),
            ep_cov_final.mean(),
            ep_energy.mean(),
            (ep_collisions > 0.0).to(torch.float32).mean(),
            synth_pdr_pct,
            total_offered,
            total_received,
            overflow_any,
        ]
    )
    vals = summary_gpu.cpu().tolist()
    elapsed_s = max(time.perf_counter() - t0, 1e-9)

    result: Dict[str, float] = {
        "eval_return_mean": float(vals[0]),
        "eval_return_std": float(vals[1]),
        "eval_ep_len_mean": float(vals[2]),
        "eval_alive_uavs_mean": float(vals[3]),
        "eval_gcs_tx_mean": float(vals[4]),
        "eval_term_rate": float(vals[5]),
        "eval_aoi_mean": float(vals[6]),
        "eval_coverage_mean": float(vals[7]),
        "eval_energy_mean": float(vals[8]),
        "eval_collision_rate": float(vals[9]),
        "eval_matured_pdr_pct": float(vals[10]),
        "eval_gcs_offered": float(vals[11]),
        "eval_gcs_received": float(vals[12]),
        "eval_overflow": float(vals[13]),
        "eval_envs": float(num_envs),
        "eval_wall_s": float(elapsed_s),
        "eval_sps": float(num_envs * horizon_i / elapsed_s),
        "eval_aoi_scope": "blackout_uav_age_in_steps_not_gcs_data_aoi" if _is_warp_env(eval_env) else "synthetic_aoi_model",
        "eval_coverage_scope": "GCS_true_target_coverage" if _is_warp_env(eval_env) else "synthetic_coverage_model",
        "eval_energy_scope": "flight_plus_radio_battery_debit_j" if _is_warp_env(eval_env) else "synthetic_energy_j",
        "eval_collision_scope": "unsafe_geometry_risk_flag_not_physical_impact" if _is_warp_env(eval_env) else "synthetic_collision_model",
        "eval_pdr_scope": "synthetic_delivery_queue_at_cutoff_not_UavNetSim_TTL_cohort" if not _is_warp_env(eval_env) else "pending_aggregate_read",
    }

    # The real PDR definition is only valid for completed, TTL-matured,
    # non-invalid cohorts. A zero/partial at cutoff is NOT a matured-PDR.
    # Errors propagate rather than silently accepting a synthetic fallback.
    if _is_warp_env(eval_env):
        from scripts.gpu.one_hop_metrics_v387 import (
            accumulate_neighbor82_completed_v387,
            neighbor82_snapshot_before_reset_v388,
        )
        done_np = np.ones((num_envs,), dtype=np.bool_)
        _snapshot = neighbor82_snapshot_before_reset_v388(eval_env.world.network, done_np)
        score = accumulate_neighbor82_completed_v387(eval_env.world.network, done_np)
        matured = score.get("matured_valid_pdr_percent_v393")
        result["eval_matured_pdr_pct"] = float(matured) if matured is not None else None
        result["eval_gcs_offered"] = float(score["generated_to_gcs"])
        result["eval_gcs_received"] = float(score["delivered_to_gcs"])
        result["eval_matured_valid_episodes"] = float(score["matured_valid_completed_episodes_v393"])
        result["eval_matured_valid_offered"] = float(score["matured_valid_offered_v393"])
        result["eval_matured_valid_received"] = float(score["matured_valid_received_v393"])
        result["eval_invalid_cohort_episodes"] = float(score["invalid_episodes"])
        result["eval_unmatured_cohort_episodes"] = float(score["unmatured_episodes"])
        result["eval_pdr_scope"] = "completed_valid_TTL_matured_cohorts_only"
        result["eval_gcs_cutoff_pdr_pct"] = (
            float(score["completed_pdr_percent"])
            if score["completed_pdr_percent"] is not None else None
        )

    return result


# ---------------------------------------------------------------------------
# Async GPU 1 Evaluation Worker (Mode B: train_plus_async_eval)
# ---------------------------------------------------------------------------
def _is_warp_env(env):
    base = env.world_env if isinstance(env, WorldLearnerDeviceBridge) else env
    return isinstance(base, WarpOneHopZeroSyncAdapter)


def _make_env(
    *, use_warp: bool, num_envs: int, obs_dim: int, cont_dim: int,
    disc_dim: int, horizon: int, device: torch.device, seed: int,
    reward_mode: str = "zhang_oracle_v392", strict_host_checks: bool = False,
    world_device: Optional[str] = None,
) -> Any:
    physical_device = device if world_device is None else resolve_device(str(world_device))
    if use_warp:
        env = WarpOneHopZeroSyncAdapter(
            num_envs=num_envs, device=physical_device, seed=seed, horizon=horizon,
            learned_ack_power_v392=(cont_dim == 5), strict_host_checks=strict_host_checks,
            reward_mode=reward_mode,
        )
    else:
        env = SyntheticNeighbor82Env(
            num_envs=num_envs, num_agents=NUM_AGENTS_DEFAULT, obs_dim=obs_dim,
            cont_dim=cont_dim, disc_dim=disc_dim, horizon=horizon,
            device=physical_device, seed=seed,
        )
    if world_device is not None:
        return WorldLearnerDeviceBridge(env, device)
    return env


def _async_eval_worker(
    args_dict: Dict[str, Any],
    eval_device_str: str,
    weight_queue: mp.Queue,
    result_queue: mp.Queue,
) -> None:
    """Dedicated OS process on GPU 1 running non-blocking vectorized eval."""
    configure_strict_fp32(deterministic=bool(args_dict.get("deterministic", False)))
    device = resolve_device(eval_device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    eval_env = _make_env(
        use_warp=bool(args_dict["use_warp_world"]),
        num_envs=int(args_dict["eval_envs"]),
        obs_dim=int(args_dict["obs_dim"]),
        cont_dim=int(args_dict["cont_dim"]),
        disc_dim=int(args_dict["disc_dim"]),
        horizon=int(args_dict["eval_horizon"]),
        device=device,
        world_device=args_dict.get("world_device"),
        seed=int(args_dict["seed"]) + 10_000,
        reward_mode=str(args_dict.get("reward_mode", "zhang_oracle_v392")),
        strict_host_checks=False,
    )
    eval_agent = build_agent(
        algo=args_dict["algo"],
        share_param=bool(args_dict["share_param"]),
        num_agents=NUM_AGENTS_DEFAULT,
        obs_dim=eval_env.obs_dim,
        cont_dim=int(args_dict["cont_dim"]),
        disc_dim=int(args_dict["disc_dim"]),
        device=device,
        seed=int(args_dict["seed"]) + 10_000,
        num_envs=int(args_dict["eval_envs"]),
        dist_loss=str(args_dict.get("dist_loss", "c51")),
        xy_geometry=str(args_dict.get("xy_geometry", "radial_disk")),
        matd3_pre_tanh_l2=args_dict.get("matd3_pre_tanh_l2"),
        matd3_actor_feature_norm=bool(args_dict.get("matd3_actor_feature_norm", False)),
        deterministic=bool(args_dict.get("deterministic", False)),
        q1_preset=str(args_dict.get("q1_preset", "vanilla")),
        use_layer_norm=args_dict.get("use_layer_norm"),
        actor_head_bound_max=args_dict.get("actor_head_bound_max"),
        critic_warmup_updates=args_dict.get("critic_warmup_updates"),
    )

    while True:
        item = weight_queue.get()
        if item is None:
            break
        while True:
            try:
                nxt = weight_queue.get_nowait()
                if nxt is None:
                    item = None
                    break
                item = nxt
            except queue.Empty:
                break
        if item is None:
            break

        step_idx, actor_sd = item
        load_actor_weights(eval_agent, actor_sd, device)
        metrics = evaluate_vectorized(
            eval_agent,
            eval_env,
            horizon=int(args_dict["eval_horizon"]),
            seed=int(args_dict["seed"]) + 10_000,
            eval_tail_silent_steps=int(args_dict.get("eval_tail_silent_steps", 12)),
        )
        metrics["train_outer_step"] = float(step_idx)
        result_queue.put(metrics)


# ---------------------------------------------------------------------------
# Single-Process Training Loop
# ---------------------------------------------------------------------------
@dataclass
class RunSummary:
    algo: str
    mode: str
    device: str
    seed: int
    share_param: bool
    num_envs: int
    outer_steps: int
    total_env_steps: int
    total_updates: int
    wall_s: float
    env_sps: float
    last_eval: Optional[Dict[str, float]]


def run_training_process(
    args: argparse.Namespace,
    train_device_str: str,
    seed: int,
    async_eval_device_str: Optional[str] = None,
) -> RunSummary:
    configure_strict_fp32(deterministic=bool(getattr(args, "deterministic", False)))
    device = resolve_device(train_device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    if device.type == "cuda" and bool(args.use_warp_world):
        try:
            from audit.track3.t4_fp32_memory_preflight_v395 import (
                estimate_track3_fp32,
                require_free_vram,
            )

            estimate = estimate_track3_fp32(
                envs=args.num_envs,
                T=args.replay_steps_per_env,
                batch=args.batch_size,
                obs_dim=args.obs_dim,
                cont_dim=args.cont_dim,
                q_cap=200,
            )
            preflight = require_free_vram(estimate, str(device))
            print("[VRAM preflight]", preflight, flush=True)
        except ImportError:
            pass

    env = _make_env(
        use_warp=bool(args.use_warp_world),
        num_envs=int(args.num_envs),
        obs_dim=int(args.obs_dim),
        cont_dim=int(args.cont_dim),
        disc_dim=int(args.disc_dim),
        horizon=int(args.horizon),
        device=device,
        world_device=getattr(args, "world_device", None),
        seed=int(seed),
        reward_mode=str(args.reward_mode),
        strict_host_checks=bool(args.strict_host_checks),
    )
    obs_dim = int(env.obs_dim)

    replay = build_replay_buffer(
        num_envs=int(args.num_envs),
        steps_per_env=int(args.replay_steps_per_env),
        num_agents=NUM_AGENTS_DEFAULT,
        obs_dim=obs_dim,
        cont_dim=int(args.cont_dim),
        disc_dim=int(args.disc_dim),
        device=device,
        boundary_capacity=int(args.boundary_capacity),
    )
    agent = build_agent(
        algo=args.algo,
        share_param=bool(args.share_param),
        num_agents=NUM_AGENTS_DEFAULT,
        obs_dim=obs_dim,
        cont_dim=int(args.cont_dim),
        disc_dim=int(args.disc_dim),
        device=device,
        seed=int(seed),
        num_envs=int(args.num_envs),
        dist_loss=str(args.dist_loss),
        xy_geometry=str(args.xy_geometry),
        matd3_pre_tanh_l2=args.matd3_pre_tanh_l2,
        matd3_actor_feature_norm=bool(args.matd3_actor_feature_norm),
        deterministic=bool(getattr(args, "deterministic", False)),
        q1_preset=str(getattr(args, "q1_preset", "vanilla")),
        use_layer_norm=getattr(args, "use_layer_norm", None),
        actor_head_bound_max=getattr(args, "actor_head_bound_max", None),
        critic_warmup_updates=getattr(args, "critic_warmup_updates", None),
    )

    # Restore exact full training state when --resume-from is supplied
    start_step = 0
    total_updates = 0
    last_eval: Optional[Dict[str, float]] = None
    best_eval_return = -float("inf")

    if args.resume_from is not None:
        obs, start_step, total_updates, last_eval, best_eval_return = load_full_checkpoint(
            Path(args.resume_from),
            args=args,
            agent=agent,
            replay=replay,
            env=env,
            device=device,
        )
        print(
            f"[RESUME] Restored {args.algo} session from {args.resume_from} "
            f"(step={start_step}, updates={total_updates})",
            flush=True,
        )
    else:
        obs = env.reset(seed=int(seed))

    def _raw_update_step() -> Dict[str, torch.Tensor]:
        batch = replay.sample(int(args.batch_size))
        return agent.update(batch)

    use_compile = bool(args.compile) and device.type == "cuda"
    if use_compile:
        compiled_update = torch.compile(_raw_update_step, mode="reduce-overhead")

        def update_step() -> Dict[str, torch.Tensor]:
            if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            return compiled_update()
    else:
        update_step = _raw_update_step

    eval_env = None
    weight_q: Optional[mp.Queue] = None
    result_q: Optional[mp.Queue] = None
    eval_proc: Optional[mp.Process] = None

    if async_eval_device_str is not None:
        ctx = mp.get_context("spawn")
        weight_q = ctx.Queue(maxsize=4)
        result_q = ctx.Queue(maxsize=32)
        args_dict = vars(args).copy()
        args_dict["obs_dim"] = obs_dim
        args_dict["seed"] = int(seed)
        eval_proc = ctx.Process(
            target=_async_eval_worker,
            args=(args_dict, async_eval_device_str, weight_q, result_q),
            daemon=True,
        )
        eval_proc.start()
    elif int(args.eval_interval) > 0 and int(args.eval_envs) > 0:
        eval_env = _make_env(
            use_warp=bool(args.use_warp_world),
            num_envs=int(args.eval_envs),
            obs_dim=obs_dim,
            cont_dim=int(args.cont_dim),
            disc_dim=int(args.disc_dim),
            horizon=int(args.eval_horizon),
            device=device,
            world_device=getattr(args, "world_device", None),
            seed=int(seed) + 10_000,
            reward_mode=str(args.reward_mode),
            strict_host_checks=False,
        )

    outer_steps = int(args.outer_steps)
    warmup_outer = int(args.warmup_outer_steps)
    utd = int(args.utd)
    log_interval = max(1, int(args.log_interval))
    ckpt_interval = int(args.checkpoint_interval)

    acc_reward = torch.zeros((), dtype=torch.float32, device=device)
    acc_critic_loss = torch.zeros((), dtype=torch.float32, device=device)
    acc_actor_loss = torch.zeros((), dtype=torch.float32, device=device)
    acc_invalid = torch.zeros((), dtype=torch.bool, device=device)
    acc_steps_in_window = 0
    acc_updates = 0

    has_norm_hook = hasattr(agent, "update_normalizers")
    has_noise_reset = hasattr(agent, "reset_exploration_noise")

    t_start = time.perf_counter()
    t_log = t_start
    completed_step = start_step

    try:
        for step in range(start_step + 1, outer_steps + 1):
            # Uniform random warmup before learning_starts (T3 runner fix)
            if step <= warmup_outer:
                geom = getattr(agent, "xy_geometry", getattr(agent.cfg, "xy_geometry", "box"))
                cont, disc = sample_uniform_warmup_actions(
                    obs, agent.adapter, int(args.disc_dim), xy_geometry=str(geom)
                )
            else:
                cont, disc = agent_act(agent, obs, deterministic=False)

            next_obs, reward, terminated, truncated, done, info = env.step(cont, disc, auto_reset=True)

            # Update GPU obs & return-scaled reward normalizers (done = terminated | truncated)
            if has_norm_hook:
                agent.update_normalizers(obs, reward, done)
            if has_noise_reset:
                agent.reset_exploration_noise(done)

            replay.add_step(
                obs=obs,
                act_cont=cont,
                reward=reward,
                next_obs=next_obs,
                terminated=terminated,
                truncated=truncated,
                act_disc=disc,
            )

            acc_invalid |= (info["overflow"] != 0).any() | (~torch.isfinite(reward)).any()
            obs = info["reset_obs"]
            acc_reward.add_(reward.mean())
            acc_steps_in_window += 1
            completed_step = step

            if step > warmup_outer and len(replay) >= int(args.batch_size):
                for _ in range(utd):
                    metrics = update_step()
                    total_updates += 1
                    acc_updates += 1
                    if isinstance(metrics, dict):
                        c_l = metrics.get("critic_loss")
                        a_l = metrics.get("actor_loss")
                        if isinstance(c_l, torch.Tensor):
                            acc_critic_loss.add_(c_l.detach())
                        if isinstance(a_l, torch.Tensor):
                            acc_actor_loss.add_(a_l.detach())

            # Periodic single-point telemetry sync
            if step % log_interval == 0 or step == outer_steps:
                now = time.perf_counter()
                dt = max(now - t_log, 1e-9)
                steps_win = max(1, acc_steps_in_window)
                denom_u = float(max(1, acc_updates))
                vals = torch.stack(
                    [
                        acc_reward / float(steps_win),
                        acc_critic_loss / denom_u,
                        acc_actor_loss / denom_u,
                        acc_invalid.to(torch.float32),
                    ]
                ).cpu().tolist()
                if vals[3] != 0.0:
                    raise RuntimeError(
                        "Invalid GPU episode detected: MAC overflow or non-finite reward."
                    )
                acc_invalid.zero_()
                acc_reward.zero_()
                acc_critic_loss.zero_()
                acc_actor_loss.zero_()
                acc_steps_in_window = 0
                acc_updates = 0
                sps = (steps_win * int(args.num_envs)) / dt
                print(
                    f"[{args.algo.upper()} | {device} | seed={seed}] "
                    f"step={step}/{outer_steps} env_steps={step * args.num_envs:,} "
                    f"updates={total_updates:,} sps={sps:,.0f} "
                    f"rew={vals[0]:.4f} q_loss={vals[1]:.4f} pi_loss={vals[2]:.4f}",
                    flush=True,
                )
                t_log = now

            # Evaluation hook
            if int(args.eval_interval) > 0 and step % int(args.eval_interval) == 0:
                if weight_q is not None:
                    try:
                        weight_q.put_nowait((step, extract_actor_weights_cpu(agent)))
                    except queue.Full:
                        pass
                elif eval_env is not None:
                    last_eval = evaluate_vectorized(
                        agent,
                        eval_env,
                        horizon=int(args.eval_horizon),
                        seed=int(seed) + 10_000,
                        eval_tail_silent_steps=int(args.eval_tail_silent_steps),
                    )
                    print(
                        f"  [EVAL inline step={step}] ret={last_eval['eval_return_mean']:.3f} "
                        f"pdr={(str(round(last_eval['eval_matured_pdr_pct'], 1)) if last_eval['eval_matured_pdr_pct'] is not None else 'N/A')}% "
                        f"aoi={last_eval['eval_aoi_mean']:.2f} "
                        f"cov={last_eval['eval_coverage_mean']:.3f} "
                        f"E={last_eval['eval_energy_mean']:.3f} "
                        f"coll={last_eval['eval_collision_rate']:.3f} "
                        f"sps={last_eval['eval_sps']:,.0f}",
                        flush=True,
                    )
                    if args.checkpoint_dir is not None and last_eval["eval_return_mean"] > best_eval_return:
                        best_eval_return = last_eval["eval_return_mean"]
                        out = Path(args.checkpoint_dir)
                        out.mkdir(parents=True, exist_ok=True)
                        agent.save(out / f"{args.algo}_seed{seed}_best_policy.pt")

            # Drain async eval results
            if result_q is not None:
                while True:
                    try:
                        last_eval = result_q.get_nowait()
                        print(
                            f"  [EVAL async@{int(last_eval['train_outer_step'])}] "
                            f"ret={last_eval['eval_return_mean']:.3f} "
                            f"pdr={(str(round(last_eval['eval_matured_pdr_pct'], 1)) if last_eval['eval_matured_pdr_pct'] is not None else 'N/A')}% "
                            f"aoi={last_eval['eval_aoi_mean']:.2f} "
                            f"cov={last_eval['eval_coverage_mean']:.3f}",
                            flush=True,
                        )
                    except queue.Empty:
                        break

            # Periodic rolling full-session checkpoint (atomic overwrite)
            if (
                args.checkpoint_dir is not None
                and ckpt_interval > 0
                and step % ckpt_interval == 0
                and step < outer_steps
            ):
                out = Path(args.checkpoint_dir)
                rolling = out / f"{args.algo}_seed{seed}_latest_full_session.pt"
                save_full_checkpoint(
                    rolling,
                    args=args,
                    agent=agent,
                    replay=replay,
                    env=env,
                    obs=obs,
                    step=completed_step,
                    total_updates=total_updates,
                    seed=seed,
                    device=device,
                    last_eval=last_eval,
                    best_eval_return=best_eval_return,
                )
    finally:
        if weight_q is not None and eval_proc is not None:
            weight_q.put(None)
            eval_proc.join(timeout=60)
            if result_q is not None:
                while True:
                    try:
                        last_eval = result_q.get_nowait()
                    except queue.Empty:
                        break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = max(time.perf_counter() - t_start, 1e-9)
    ran_steps = max(0, completed_step - start_step)
    total_env_steps = completed_step * int(args.num_envs)

    if args.checkpoint_dir is not None:
        out = Path(args.checkpoint_dir)
        out.mkdir(parents=True, exist_ok=True)
        tag = f"{args.algo}_seed{seed}_E{args.num_envs}_T{args.replay_steps_per_env}_{device.type}"
        policy_file = out / f"{tag}_policy_optimizer.pt"
        agent.save(policy_file)

        full_saved = False
        full_file = out / f"{tag}_full_session.pt"
        if bool(args.save_full_checkpoint):
            save_full_checkpoint(
                full_file,
                args=args,
                agent=agent,
                replay=replay,
                env=env,
                obs=obs,
                step=completed_step,
                total_updates=total_updates,
                seed=seed,
                device=device,
                last_eval=last_eval,
                best_eval_return=best_eval_return,
            )
            full_saved = True

        meta = {
            "schema": "V395_UNIFIED_E2E_MANIFEST",
            "algo": args.algo,
            "seed": int(seed),
            "device": str(device),
            "learner_device": str(device),
            "world_device": str(getattr(env, "world_device", env.device)),
            "cross_device_transfers": str(getattr(env, "world_device", env.device)) != str(device),
            "exact_resume_supported": full_saved,
            "full_session_path": str(full_file) if full_saved else None,
            "policy_path": str(policy_file),
            "envs": int(args.num_envs),
            "replay_T": int(args.replay_steps_per_env),
            "batch": int(args.batch_size),
            "completed_outer_steps": int(completed_step),
            "completed_updates": int(total_updates),
            "source_mode": "real_neighbor82" if args.use_warp_world else "synthetic_self_test",
            "matd3_pre_tanh_l2": getattr(agent.cfg, "pre_tanh_l2_weight", 0.0),
            "matd3_actor_feature_norm": bool(args.matd3_actor_feature_norm),
            "deterministic": bool(getattr(args, "deterministic", False)),
            "q1_preset": str(getattr(args, "q1_preset", "vanilla")),
            "use_layer_norm": getattr(agent.cfg, "use_layer_norm", False),
            "actor_head_bound_max": getattr(agent.cfg, "actor_head_bound_max", 0.0),
            "critic_warmup_updates": agent.cfg.critic_warmup_updates,
            "resolved_agent_config": asdict(agent.cfg),
            "actor_metric_scope": "learned raw components before action mapping; component tanh derivative is not executed-action Jacobian",
            "actor_metric_aggregation": "include only actor_diagnostics_count > 0; weight by count",
            "requested_stabilizers": {k: getattr(args, k, None) for k in (
                "q1_preset", "matd3_pre_tanh_l2", "use_layer_norm",
                "actor_head_bound_max", "critic_warmup_updates")},
            "last_eval": last_eval,
        }
        (out / f"{tag}_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")

    return RunSummary(
        algo=args.algo,
        mode=args.mode,
        device=str(device),
        seed=int(seed),
        share_param=bool(args.share_param),
        num_envs=int(args.num_envs),
        outer_steps=int(completed_step),
        total_env_steps=int(total_env_steps),
        total_updates=int(total_updates),
        wall_s=float(wall_s),
        env_sps=float((ran_steps * int(args.num_envs)) / wall_s),
        last_eval=last_eval,
    )


# ---------------------------------------------------------------------------
# Mode A Launcher: 2 Independent OS Processes Pinned to cuda:0 and cuda:1
# ---------------------------------------------------------------------------
def launch_dual_seed_mode(args: argparse.Namespace) -> int:
    """Spawn 2 isolated OS processes (CUDA_VISIBLE_DEVICES=0 and 1, 0 PCIe sync)."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError(
            f"--mode dual_seed requires >=2 CUDA GPUs, found "
            f"{torch.cuda.device_count() if torch.cuda.is_available() else 0}."
        )

    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--algo",
        args.algo,
        "--dist-loss",
        args.dist_loss,
        "--xy-geometry",
        args.xy_geometry,
        "--reward-mode",
        args.reward_mode,
        "--share-param" if args.share_param else "--independent-param",
        "--num-envs",
        str(args.num_envs),
        "--replay-steps-per-env",
        str(args.replay_steps_per_env),
        "--boundary-capacity",
        str(args.boundary_capacity),
        "--batch-size",
        str(args.batch_size),
        "--utd",
        str(args.utd),
        "--outer-steps",
        str(args.outer_steps),
        "--warmup-outer-steps",
        str(args.warmup_outer_steps),
        "--horizon",
        str(args.horizon),
        "--obs-dim",
        str(args.obs_dim),
        "--cont-dim",
        str(args.cont_dim),
        "--disc-dim",
        str(args.disc_dim),
        "--eval-envs",
        str(args.eval_envs),
        "--eval-interval",
        str(args.eval_interval),
        "--eval-horizon",
        str(args.eval_horizon),
        "--eval-tail-silent-steps",
        str(args.eval_tail_silent_steps),
        "--log-interval",
        str(args.log_interval),
        "--checkpoint-interval",
        str(args.checkpoint_interval),
        "--mode",
        "single_gpu",
        "--device",
        "cuda:0",
    ]
    if getattr(args, "world_device", None) is not None:
        base_cmd.extend(["--world-device", str(args.world_device)])
    if args.compile:
        base_cmd.append("--compile")
    if args.strict_host_checks:
        base_cmd.append("--strict-host-checks")
    if args.checkpoint_dir is not None:
        base_cmd.extend(["--checkpoint-dir", str(args.checkpoint_dir)])
    if args.matd3_actor_feature_norm:
        base_cmd.append("--matd3-actor-feature-norm")
    if getattr(args, "deterministic", False):
        base_cmd.append("--deterministic")
    if getattr(args, "q1_preset", "vanilla") != "vanilla":
        base_cmd.extend(["--q1-preset", str(args.q1_preset)])
    if getattr(args, "use_layer_norm", None) is not None:
        base_cmd.append("--use-layer-norm" if args.use_layer_norm else "--no-use-layer-norm")
    for name in ("matd3_pre_tanh_l2", "actor_head_bound_max", "critic_warmup_updates"):
        value = getattr(args, name, None)
        if value is not None:
            base_cmd.extend(["--" + name.replace("_", "-"), str(value)])
    if args.save_full_checkpoint:
        base_cmd.append("--save-full-checkpoint")
    if args.self_test:
        base_cmd.append("--self-test")
    elif args.use_warp_world:
        base_cmd.append("--use-warp-world")
    else:
        base_cmd.append("--synthetic-self-test")

    seeds = [int(args.seed), int(args.seed2)]
    procs = []
    for gpu_idx, seed in enumerate(seeds):
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        cmd = base_cmd + ["--seed", str(seed)]
        print(f"[Mode A dual_seed] Launching GPU {gpu_idx} ({args.algo}, seed={seed})", flush=True)
        procs.append(subprocess.Popen(cmd, env=env_vars))

    rcs = [p.wait() for p in procs]
    return 0 if all(rc == 0 for rc in rcs) else 1


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified End-to-End Kaggle 2xT4 FP32 Training & Vectorized Eval Runner"
    )
    p.add_argument("--algo", choices=ALL_ALGOS, default="fast_matd3_simbav2")
    p.add_argument("--dist-loss", choices=("c51", "hl_gauss"), default="c51")
    p.add_argument("--xy-geometry", choices=("radial_disk", "box"), default="radial_disk")
    p.add_argument("--reward-mode", type=str, default="zhang_oracle_v392")
    p.add_argument("--matd3-pre-tanh-l2", type=float, default=None,
                   help="MATD3 raw-logit L2. Omit for preset default; explicit zero disables it.")
    p.add_argument("--matd3-actor-feature-norm", action="store_true",
                   help="Optional unit-norm features before the MATD3 actor's final layer.")
    p.add_argument("--deterministic", action="store_true", default=False,
                   help="Enable deterministic CUDA/cuBLAS algorithms and deterministic C51 projection.")
    p.add_argument("--q1-preset", choices=("vanilla", "q1_layernorm", "v399_stable"), default="vanilla",
                   help="Baseline / V399 stabilization preset (default: vanilla).")
    p.add_argument("--use-layer-norm", action=argparse.BooleanOptionalAction, default=None,
                   help="Enable post-Linear pre-Activation LayerNorm on Canonical MATD3/MASAC trunks.")
    p.add_argument("--actor-head-bound-max", type=float, default=None,
                   help="Exact Cauchy-Schwarz continuous head bound R (e.g. 2.5) for FastMATD3SimbaV2.")
    p.add_argument("--critic-warmup-updates", type=int, default=None,
                   help="Number of initial critic-only updates before unfreezing actor updates.")

    param_grp = p.add_mutually_exclusive_group()
    param_grp.add_argument("--share-param", dest="share_param", action="store_true", default=True)
    param_grp.add_argument("--independent-param", dest="share_param", action="store_false")

    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--replay-steps-per-env", type=int, default=977)
    p.add_argument(
        "--replay-capacity", type=int, default=None,
        help="Requested transition capacity across all environments; rounded UP to E*T slots (e.g. 1M/E1024 => T977).",
    )
    p.add_argument("--boundary-capacity", type=int, default=32768)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--utd", type=int, default=2)
    p.add_argument("--outer-steps", type=int, default=200)
    p.add_argument("--warmup-outer-steps", type=int, default=4)
    p.add_argument("--horizon", type=int, default=1000)
    p.add_argument("--obs-dim", type=int, default=90)
    p.add_argument("--cont-dim", type=int, default=4)
    p.add_argument("--disc-dim", type=int, default=8)

    p.add_argument("--eval-envs", type=int, default=256)
    p.add_argument("--eval-interval", type=int, default=50)
    p.add_argument("--eval-horizon", type=int, default=200)
    p.add_argument("--eval-tail-silent-steps", type=int, default=12)
    p.add_argument("--log-interval", type=int, default=25)

    p.add_argument(
        "--mode",
        choices=("dual_seed", "train_plus_async_eval", "single_gpu"),
        default="dual_seed",
    )
    p.add_argument("--device", "--learner-device", dest="device", type=str, default="cuda:0")
    p.add_argument("--world-device", type=str, default=None,
                   help="World device; omit to use learner device. CPU/CUDA mixing uses explicit synchronizing transfers.")
    p.add_argument("--eval-device", type=str, default="cuda:1")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--seed2", type=int, default=45)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--strict-host-checks", action="store_true", default=False)

    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--checkpoint-interval", type=int, default=0)
    p.add_argument("--save-full-checkpoint", action="store_true", default=False)
    p.add_argument("--resume-from", type=Path, default=None)

    world_group = p.add_mutually_exclusive_group()
    world_group.add_argument(
        "--use-warp-world",
        dest="use_warp_world",
        action="store_true",
        default=True,
        help="Use real V394 Neighbor82 Warp simulator (production default).",
    )
    world_group.add_argument(
        "--synthetic-self-test",
        dest="use_warp_world",
        action="store_false",
        help="Synthetic environment for correctness smoke ONLY.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run fast smoke benchmark using SyntheticNeighbor82Env.",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        validate_preset_options(args.algo, args.q1_preset, args.matd3_pre_tanh_l2,
                                args.matd3_actor_feature_norm, args.use_layer_norm,
                                args.actor_head_bound_max, args.critic_warmup_updates)
    except ValueError as exc:
        parser.error(str(exc))
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if int(args.num_envs) <= 0:
        parser.error("--num-envs must be positive")
    if args.replay_capacity is not None:
        if int(args.replay_capacity) <= 0:
            parser.error("--replay-capacity must be positive")
        # Ceil division is essential: 1,000,000/1024 = 977 time rows, not 976.
        args.replay_steps_per_env = (
            int(args.replay_capacity) + int(args.num_envs) - 1
        ) // int(args.num_envs)
    if int(args.replay_steps_per_env) < 2:
        parser.error("Replay needs at least 2 time slots per environment")

    if args.self_test:
        args.use_warp_world = False
        if not torch.cuda.is_available():
            args.mode = "single_gpu"
            args.device = "cpu"
            args.num_envs = min(args.num_envs, 64)
            args.replay_steps_per_env = min(args.replay_steps_per_env, 32)
            args.batch_size = min(args.batch_size, 128)
            args.eval_envs = min(args.eval_envs, 32)
        args.outer_steps = min(args.outer_steps, 12)
        args.warmup_outer_steps = min(args.warmup_outer_steps, 2)
        args.eval_interval = min(args.eval_interval, 6)
        args.eval_horizon = min(args.eval_horizon, 24)
        args.horizon = min(args.horizon, 40)
        args.log_interval = min(args.log_interval, 4)

    if not args.use_warp_world and not args.self_test:
        parser.error("Synthetic environment requires --self-test.")

    if args.mode == "dual_seed":
        return launch_dual_seed_mode(args)

    async_dev = args.eval_device if args.mode == "train_plus_async_eval" else None
    if async_dev is not None and (not torch.cuda.is_available() or torch.cuda.device_count() < 2):
        raise RuntimeError("--mode train_plus_async_eval requires >=2 CUDA GPUs.")

    summary = run_training_process(
        args,
        train_device_str=args.device,
        seed=args.seed,
        async_eval_device_str=async_dev,
    )
    print(json.dumps(summary.__dict__, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

