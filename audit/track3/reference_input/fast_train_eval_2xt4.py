#!/usr/bin/env python3
"""Kaggle 2xT4 Strict-FP32 Zero-Sync Training & Vectorized GPU Eval Launcher.

Adjudicated architecture (Track 1 + Track 2 + Track 3, V394 Neighbor82):
- Strict IEEE-754 FP32 (no AMP, no FP16, no TF32).
- 100% GPU-resident pipeline on 1x Tesla T4 (~5.56 GiB VRAM for E=1024,
  T=977 => R=1,000,448 strict FP32 transitions, B=2048, q_cap=200).
- Three execution modes for Kaggle 2xT4 (PCIe Gen3, no NVLink, no DDP):
    * dual_seed (Mode A, default): spawns 2 independent OS processes pinned to
      CUDA_VISIBLE_DEVICES=0 and CUDA_VISIBLE_DEVICES=1 (0 B/step PCIe sync).
    * train_plus_async_eval (Mode B): GPU 0 trains continuously while GPU 1
      runs non-blocking vectorized eval on the latest actor weights (~2.1 MiB).
    * single_gpu: runs training + inline vectorized eval on a single device.
- Zero-sync Warp-CUDA DLPack adapter (`WarpOneHopZeroSyncAdapter`) for
  `OneHopWorldV365`, with a built-in vectorized `SyntheticNeighbor82Env` for
  `--self-test` smoke benchmarking on CPU or Kaggle 2xT4.
- Vectorized `evaluate_vectorized()` with ZERO host syncs inside the horizon
  loop and exactly 1 batched host sync at the end of evaluation.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

# Ensure sibling modules in `baselines_clean/` are importable when run directly.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

# Physical RF constants for Neighbor82 (V394 contract).
P_MIN_W: float = 0.025
P_MAX_W: float = 0.500
P_ACK_MAX_W: float = 0.100
ALIVE_OBS_INDEX: int = 9
NUM_AGENTS_DEFAULT: int = 6
DISC_DIM_DEFAULT: int = 8  # 0=SILENT, 1..6=UAV0..5, 7=GCS


# ---------------------------------------------------------------------------
# Strict IEEE-754 FP32 Enforcement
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


# ---------------------------------------------------------------------------
# Zero-Sync Vectorized Environment Interface & Synthetic Neighbor82 Env
# ---------------------------------------------------------------------------
class SyntheticNeighbor82Env:
    """Vectorized GPU/CPU Neighbor82-compatible environment for `--self-test`.

    Matches the exact Neighbor82 V394 ABI:
      - obs:        (E, N, obs_dim) float32; obs[..., 9] = alive flag (1.0/0.0),
                    obs[..., -disc_dim:] = valid 1-hop destination mask (col 0 always 1).
      - cont_act:   (E, N, cont_dim) float32 in [-1, 1] ([ax, ay, p_hello, p_data, ...]).
      - disc_act:   (E, N) uint8/int64 in [0, disc_dim - 1].
      - reward:     (E,) float32 team reward.
      - terminated: (E,) uint8 (1 only on true failure/battery depletion).
      - truncated:  (E,) uint8 (1 on horizon cutoff; preserves Bellman bootstrap).
      - done:       (E,) uint8 (terminated | truncated; triggers unconditional auto-reset).
    Zero host syncs inside `reset()` and `step()`.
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

        # Persistent GPU state buffers (allocated once, zero per-step allocations).
        self._pos = torch.zeros((self.num_envs, self.num_agents, 2), dtype=torch.float32, device=self.device)
        self._vel = torch.zeros((self.num_envs, self.num_agents, 2), dtype=torch.float32, device=self.device)
        self._battery = torch.ones((self.num_envs, self.num_agents), dtype=torch.float32, device=self.device)
        self._step_count = torch.zeros((self.num_envs,), dtype=torch.int32, device=self.device)
        self._obs_buf = torch.zeros(
            (self.num_envs, self.num_agents, self.obs_dim), dtype=torch.float32, device=self.device
        )
        self._overflow = torch.zeros((self.num_envs,), dtype=torch.uint8, device=self.device)

    @torch.no_grad()
    def reset(self, seed: Optional[int] = None) -> torch.Tensor:
        if seed is not None:
            self._gen.manual_seed(int(seed))
        self._pos.uniform_(-0.8, 0.8, generator=self._gen)
        self._vel.zero_()
        self._battery.fill_(1.0)
        self._step_count.zero_()
        self._overflow.zero_()
        return self._build_obs()

    @torch.no_grad()
    def _build_obs(self) -> torch.Tensor:
        obs = self._obs_buf
        obs.zero_()
        alive = (self._battery > 0.0).to(torch.float32)

        # Populate structured low-index kinematics + battery + alive flag at index 9.
        obs[..., 0:2] = self._pos
        obs[..., 2:4] = self._vel
        obs[..., 4] = self._battery
        obs[..., 5] = (self._step_count.to(torch.float32) / float(max(1, self.horizon))).unsqueeze(-1)
        obs[..., ALIVE_OBS_INDEX] = alive

        # Valid 1-hop destination mask in last `disc_dim` features.
        # Col 0 (SILENT) is always 1.0; cols 1..N are alive peers (no self-loop); col 7 (GCS) within radius.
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Branchless, zero-sync step with unconditional auto-reset on done envs."""
        alive = self._battery > 0.0
        alive_f = alive.to(torch.float32)

        # Project XY acceleration onto unit disk (matching Warp physical dynamics).
        xy = cont_action[..., :2]
        xy_norm = torch.linalg.vector_norm(xy, dim=-1, keepdim=True).clamp_min(1.0)
        xy_proj = (xy / xy_norm) * alive_f.unsqueeze(-1)

        # Update kinematics.
        self._vel.mul_(0.85).add_(xy_proj, alpha=0.15)
        self._pos.add_(self._vel, alpha=0.10).clamp_(-1.0, 1.0)

        # RF energy & motion energy drain.
        rf_norm = (cont_action[..., 2:].clamp(-1.0, 1.0) + 1.0) * 0.5
        rf_drain = rf_norm.mean(dim=-1) * 0.0025 if self.cont_dim > 2 else 0.0
        motion_drain = xy_proj.square().sum(dim=-1) * 0.002 + 0.001
        self._battery.sub_((motion_drain + rf_drain) * alive_f).clamp_(min=0.0)
        self._step_count.add_(1)

        # Team reward: coverage proximity + GCS delivery bonus - energy penalty.
        gcs_tx = ((disc_action == (self.disc_dim - 1)) & alive).to(torch.float32)
        peer_tx = (((disc_action >= 1) & (disc_action <= self.num_agents)) & alive).to(torch.float32)
        proximity = (1.0 - self._pos.square().sum(dim=-1).sqrt().clamp(max=1.0)) * alive_f
        reward = (
            0.25 * proximity.mean(dim=-1)
            + 0.35 * gcs_tx.mean(dim=-1)
            + 0.10 * peer_tx.mean(dim=-1)
            - 0.05 * (motion_drain + rf_drain).mean(dim=-1)
        ).to(torch.float32)

        # Separate true termination (all UAVs dead) vs time-limit truncation.
        terminated_b = (self._battery <= 0.0).all(dim=-1)
        truncated_b = (self._step_count >= self.horizon) & (~terminated_b)
        done_b = terminated_b | truncated_b

        # Build true terminal/next observation BEFORE auto-reset (for replay next_obs).
        next_obs = self._build_obs()

        # Unconditional branchless auto-reset on GPU (0 host syncs).
        done_2d = done_b.view(self.num_envs, 1, 1)
        done_1d = done_b.view(self.num_envs, 1)
        fresh_pos = torch.empty_like(self._pos).uniform_(-0.8, 0.8, generator=self._gen)
        self._pos = torch.where(done_2d, fresh_pos, self._pos)
        self._vel = torch.where(done_2d, torch.zeros_like(self._vel), self._vel)
        self._battery = torch.where(done_1d, torch.ones_like(self._battery), self._battery)
        self._step_count = torch.where(done_b, torch.zeros_like(self._step_count), self._step_count)

        # Post-reset observation for the next rollout step (identical to next_obs on non-done envs).
        reset_obs = self._build_obs()
        info = {
            "reset_obs": reset_obs,
            "alive_count": alive_f.sum(dim=-1),
            "gcs_tx_count": gcs_tx.sum(dim=-1),
            "overflow": self._overflow,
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
    """Zero-copy Warp-CUDA <-> PyTorch DLPack adapter for `OneHopWorldV365`.

    Implements Track 1 (D5-01/D5-02) + Track 3 (§4.1) zero-sync design:
      - Shares the active PyTorch CUDA stream via `wp.stream_from_torch(...)`.
      - Uses `wp.from_torch(...)` / `wp.to_torch(...)` with 0-byte PCIe copy.
      - Calls unconditional `world.auto_reset_gpu()` (no `if bool(done.any()):`).
      - Separates `terminated` (for Bellman bootstrap) from `done` (for reset).
      - Keeps `prior_hello`, `prior_data`, and optional `prior_ack` on GPU.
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
    ) -> None:
        import warp as wp
        from dataclasses import replace as dc_replace
        from scripts.gpu.one_hop_world_v365 import (
            OneHopWorldV365,
            hop_observation95_v365,
            make_one_hop_world_v365,
        )

        self.wp = wp
        self.device = resolve_device(str(device))
        self.num_envs = int(num_envs)
        self.num_agents = NUM_AGENTS_DEFAULT
        self.disc_dim = DISC_DIM_DEFAULT
        self.learned_ack_power_v392 = bool(learned_ack_power_v392)
        self.cont_dim = 5 if self.learned_ack_power_v392 else 4
        self.compact_obs = bool(compact_obs)
        self.strict_host_checks = bool(strict_host_checks)
        self._hop_obs_fn = hop_observation95_v365

        # Bind Warp to PyTorch's active CUDA stream for zero-sync DLPack sharing.
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            self._wp_stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        else:
            self._wp_stream = None

        # Instantiate OneHopWorldV365 directly on target device with Neighbor82.
        base_world = make_one_hop_world_v365(
            envs=self.num_envs,
            seed=int(seed),
            device=str(self.device),
            hello_frame_bytes=82,
            neighbor82_v377=True,
            learned_ack_power_v392=self.learned_ack_power_v392,
        )
        if int(base_world.params.horizon) != int(horizon):
            self.world = OneHopWorldV365(
                dc_replace(base_world.params, horizon=int(horizon)),
                learned_ack_power_v392=self.learned_ack_power_v392,
            )
            del base_world
        else:
            self.world = base_world

        # On-device prior RF power state (initialized to 100 mW reference).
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

    @staticmethod
    def _norm_to_watts(x: torch.Tensor, p_max: float = P_MAX_W) -> torch.Tensor:
        """Differentiable/branchless mapping [-1, 1] -> [P_MIN_W, p_max] in FP32."""
        return P_MIN_W + (x.clamp(-1.0, 1.0) + 1.0) * (0.5 * (p_max - P_MIN_W))

    @torch.no_grad()
    def _read_obs(self) -> torch.Tensor:
        obs = self._hop_obs_fn(
            self.world,
            self.prior_hello,
            self.prior_data,
            max_power_w=P_MAX_W,
            learner_device=str(self.device),
            prior_ack=self.prior_ack,
        )
        if self.compact_obs and obs.shape[-1] >= 95:
            # Optional compact90 hook if compact_peer_distance_v370 is available.
            try:
                from scripts.gpu.compact_peer_distance_v370 import compact_peer_distance_v370

                obs = compact_peer_distance_v370(obs)
            except Exception:
                pass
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
            self.world.reset()
        self.prior_hello.fill_(self._init_power_w)
        self.prior_data.fill_(self._init_power_w)
        if self.prior_ack is not None:
            self.prior_ack.fill_(self._init_power_w)
        return self._read_obs()

    @torch.no_grad()
    def step(
        self,
        cont_action: torch.Tensor,
        disc_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Zero-copy DLPack step on GPU with unconditional `auto_reset_gpu()`."""
        wp = self.wp
        obs_pre = self._read_obs()
        alive = obs_pre[..., ALIVE_OBS_INDEX] > 0.5

        exec_cont = cont_action.detach().to(device=self.device, dtype=torch.float32).contiguous()
        chosen_i32 = disc_action.detach().to(device=self.device, dtype=torch.int32).contiguous()

        h_w = torch.where(alive, self._norm_to_watts(exec_cont[..., 2], P_MAX_W), torch.full_like(self.prior_hello, P_MIN_W))
        d_w = torch.where(alive, self._norm_to_watts(exec_cont[..., 3], P_MAX_W), torch.full_like(self.prior_data, P_MIN_W))

        if self.learned_ack_power_v392 and self.prior_ack is not None:
            a_w = torch.where(
                alive, self._norm_to_watts(exec_cont[..., 4], P_ACK_MAX_W), torch.full_like(self.prior_ack, P_MIN_W)
            )
            self.world.set_ack_power_v392(a_w.contiguous())
        else:
            a_w = None

        # Zero-copy DLPack wrap onto Warp CUDA arrays (no PCIe transfer).
        xy_wp = wp.from_torch(exec_cont[..., :2].contiguous())
        dst_wp = wp.from_torch(chosen_i32)

        step_sig = inspect.signature(self.world.step_radio_power)
        if "strict" in step_sig.parameters:
            self.world.step_radio_power(xy_wp, dst_wp, h_w.contiguous(), d_w.contiguous(), strict=self.strict_host_checks)
        else:
            self.world.step_radio_power(xy_wp, dst_wp, h_w.contiguous(), d_w.contiguous())

        # Read post-step Warp buffers via zero-copy wp.to_torch.
        bufs = self.world.buffers
        reward = wp.to_torch(bufs["reward"]).to(dtype=torch.float32).clone()
        terminated = wp.to_torch(bufs["terminated"]).to(dtype=torch.uint8).clone()
        truncated = wp.to_torch(bufs["truncated"]).to(dtype=torch.uint8).clone()
        done = wp.to_torch(bufs["done"]).to(dtype=torch.uint8).clone()
        overflow = wp.to_torch(self.world.network.data["overflow"]).to(dtype=torch.uint8).clone()

        # Update prior power buffers with step's executed powers before reading next_obs.
        self.prior_hello.copy_(h_w)
        self.prior_data.copy_(d_w)
        if a_w is not None and self.prior_ack is not None:
            self.prior_ack.copy_(a_w)
        next_obs = self._read_obs()

        # Unconditional GPU auto-reset (kernel early-exits when done[e] == 0; 0 host syncs).
        if hasattr(self.world, "auto_reset_gpu"):
            self.world.auto_reset_gpu()
        else:
            self.world._reset_with_device_mask(bufs["done"])

        # Reset prior power tensors on done envs branchlessly.
        done_mask = done.bool().unsqueeze(-1)
        self.prior_hello = torch.where(done_mask, torch.full_like(self.prior_hello, self._init_power_w), self.prior_hello)
        self.prior_data = torch.where(done_mask, torch.full_like(self.prior_data, self._init_power_w), self.prior_data)
        if self.prior_ack is not None:
            self.prior_ack = torch.where(done_mask, torch.full_like(self.prior_ack, self._init_power_w), self.prior_ack)

        reset_obs = self._read_obs()
        gcs_tx = ((chosen_i32 == (self.disc_dim - 1)) & alive).to(torch.float32).sum(dim=-1)
        info = {
            "reset_obs": reset_obs,
            "alive_count": alive.to(torch.float32).sum(dim=-1),
            "gcs_tx_count": gcs_tx,
            "overflow": overflow,
        }
        return next_obs, reward, terminated, truncated, done, info


# ---------------------------------------------------------------------------
# Minimal Built-In Fallback Replay & Agent (Only if Agent A's modules absent)
# ---------------------------------------------------------------------------
class _FallbackRingReplayFP32:
    """Minimal strict-FP32 (T, E, ...) ring replay used only if Agent A's module is absent."""

    def __init__(
        self,
        num_envs: int,
        steps_per_env: int,
        num_agents: int,
        obs_dim: int,
        cont_dim: int,
        disc_dim: int = 8,
        device: torch.device | str = "cpu",
    ) -> None:
        self.E = int(num_envs)
        self.T = int(steps_per_env)
        self.N = int(num_agents)
        self.D = int(obs_dim)
        self.C = int(cont_dim)
        self.K = int(disc_dim)
        self.device = torch.device(device)
        self.obs = torch.empty((self.T, self.E, self.N, self.D), dtype=torch.float32, device=self.device)
        self.next_obs = torch.empty((self.T, self.E, self.N, self.D), dtype=torch.float32, device=self.device)
        self.cont = torch.empty((self.T, self.E, self.N, self.C), dtype=torch.float32, device=self.device)
        self.disc = torch.empty((self.T, self.E, self.N), dtype=torch.uint8, device=self.device)
        self.rew = torch.empty((self.T, self.E), dtype=torch.float32, device=self.device)
        self.term = torch.empty((self.T, self.E), dtype=torch.uint8, device=self.device)
        self.ptr = 0
        self.valid_t = 0

    @torch.no_grad()
    def add_batch(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        cont: torch.Tensor,
        disc_idx: torch.Tensor,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        self.obs[self.ptr].copy_(obs)
        self.next_obs[self.ptr].copy_(next_obs)
        self.cont[self.ptr].copy_(cont)
        self.disc[self.ptr].copy_(disc_idx.to(torch.uint8))
        self.rew[self.ptr].copy_(reward)
        self.term[self.ptr].copy_(terminated.to(torch.uint8))
        self.ptr = (self.ptr + 1) % self.T
        if self.valid_t < self.T:
            self.valid_t += 1

    @torch.no_grad()
    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        t_idx = torch.randint(0, self.valid_t, (batch_size,), device=self.device)
        e_idx = torch.randint(0, self.E, (batch_size,), device=self.device)
        obs = self.obs[t_idx, e_idx]
        next_obs = self.next_obs[t_idx, e_idx]
        disc = self.disc[t_idx, e_idx]
        return {
            "obs": obs,
            "next_obs": next_obs,
            "act_cont": self.cont[t_idx, e_idx],
            "act_disc": disc,
            "act_disc_one_hot": torch.nn.functional.one_hot(disc.long(), self.K).to(torch.float32),
            "reward": self.rew[t_idx, e_idx],
            "terminated": self.term[t_idx, e_idx].to(torch.float32),
        }

    def __len__(self) -> int:
        return self.valid_t * self.E


class _FallbackActorCriticFP32(nn.Module):
    """Minimal strict-FP32 actor-critic fallback used only if Agent A's modules are absent."""

    def __init__(self, num_agents: int, obs_dim: int, cont_dim: int, disc_dim: int, device: torch.device) -> None:
        super().__init__()
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.cont_dim = cont_dim
        self.disc_dim = disc_dim
        self.device = device
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, cont_dim + disc_dim),
        ).to(device=device, dtype=torch.float32)
        self.critic = nn.Sequential(
            nn.Linear(num_agents * (obs_dim + cont_dim + disc_dim), 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        ).to(device=device, dtype=torch.float32)
        fused = device.type == "cuda"
        self.opt = torch.optim.Adam(self.parameters(), lr=3e-4, fused=fused)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.actor(obs)
        cont = torch.tanh(out[..., : self.cont_dim])
        logits = out[..., self.cont_dim :]
        valid = obs[..., -self.disc_dim :] > 0.5
        valid = valid.clone()
        valid[..., 0] = True
        if not deterministic:
            cont = (cont + 0.1 * torch.randn_like(cont)).clamp(-1.0, 1.0)
            u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            logits = logits - torch.log(-torch.log(u))
        masked_logits = logits.masked_fill(~valid, -1e9)
        disc = masked_logits.argmax(dim=-1).to(torch.uint8)
        alive = (obs[..., ALIVE_OBS_INDEX] > 0.5).unsqueeze(-1)
        cont = torch.where(alive, cont, torch.cat([torch.zeros_like(cont[..., :2]), torch.full_like(cont[..., 2:], -1.0)], dim=-1))
        disc = torch.where(alive.squeeze(-1), disc, torch.zeros_like(disc))
        return cont, disc

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        self.opt.zero_grad(set_to_none=True)
        obs = batch["obs"]
        cont = batch["act_cont"]
        oh = batch["act_disc_one_hot"]
        rew = batch["reward"]
        q_in = torch.cat([obs, cont, oh], dim=-1).flatten(1)
        q = self.critic(q_in).squeeze(-1)
        c_loss = torch.nn.functional.mse_loss(q, rew)
        out = self.actor(obs)
        a_loss = out.square().mean() * 1e-3
        loss = c_loss + a_loss
        loss.backward()
        self.opt.step()
        return {"critic_loss": c_loss.detach(), "actor_loss": a_loss.detach()}

    def actor_state_dict_cpu(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().to("cpu", copy=True) for k, v in self.actor.state_dict().items()}

    def load_actor_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        self.actor.load_state_dict({k: v.to(self.device) for k, v in sd.items()})


# ---------------------------------------------------------------------------
# Signature-Safe Adapters for Agent A's Canonical Modules
# ---------------------------------------------------------------------------
def _filter_kwargs(fn: Any, candidates: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return candidates
    return {k: v for k, v in candidates.items() if k in params}


def build_replay_buffer(
    num_envs: int,
    steps_per_env: int,
    num_agents: int,
    obs_dim: int,
    cont_dim: int,
    disc_dim: int,
    device: torch.device,
) -> Any:
    """Instantiate Agent A's `GpuRingReplayFP32` (with clean fallback for standalone self-test)."""
    try:
        from gpu_ring_replay_1m_fp32 import GpuRingReplayFP32

        kwargs = _filter_kwargs(
            GpuRingReplayFP32.__init__,
            {
                "num_envs": num_envs,
                "time_capacity": steps_per_env,
                "steps_per_env": steps_per_env,
                "num_agents": num_agents,
                "obs_dim": obs_dim,
                "cont_dim": cont_dim,
                "disc_dim": disc_dim,
                "boundary_capacity": max(num_envs, 32768),
                "device": device,
            },
        )
        return GpuRingReplayFP32(**kwargs)
    except ImportError:
        return _FallbackRingReplayFP32(
            num_envs=num_envs,
            steps_per_env=steps_per_env,
            num_agents=num_agents,
            obs_dim=obs_dim,
            cont_dim=cont_dim,
            disc_dim=disc_dim,
            device=device,
        )


def build_agent(
    algo: str,
    share_param: bool,
    num_agents: int,
    obs_dim: int,
    cont_dim: int,
    disc_dim: int,
    device: torch.device,
    seed: int,
) -> Any:
    """Instantiate Agent A's `CanonicalMATD3FP32` or `CanonicalMASACFP32`."""
    algo_l = algo.lower()
    cls = None
    if algo_l == "matd3":
        try:
            from matd3_benchmarl_fp32 import CanonicalMATD3FP32

            cls = CanonicalMATD3FP32
        except ImportError:
            cls = None
    elif algo_l == "masac":
        try:
            from masac_benchmarl_fp32 import CanonicalMASACFP32

            cls = CanonicalMASACFP32
        except ImportError:
            cls = None
    else:
        raise ValueError(f"Unsupported --algo {algo!r}; expected 'matd3' or 'masac'.")

    if cls is None:
        return _FallbackActorCriticFP32(num_agents, obs_dim, cont_dim, disc_dim, device)

    return cls(
        num_agents=num_agents,
        obs_dim=obs_dim,
        cont_dim=cont_dim,
        disc_dim=disc_dim,
        share_param=share_param,
        device=device,
    )


def replay_add_batch(
    replay: Any,
    obs: torch.Tensor,
    next_obs: torch.Tensor,
    cont: torch.Tensor,
    disc_idx: torch.Tensor,
    reward: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    done: torch.Tensor,
) -> None:
    """Invoke `replay.add_step` (GpuRingReplayFP32) or fallback `replay.add_batch`."""
    if hasattr(replay, "add_step"):
        replay.add_step(
            obs=obs,
            act_cont=cont,
            reward=reward,
            next_obs=next_obs,
            terminated=terminated,
            truncated=truncated,
            act_disc=disc_idx,
        )
    else:
        replay.add_batch(obs, next_obs, cont, disc_idx, reward, terminated, done)


def agent_act(agent: Any, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unified zero-sync action call returning `(cont_f32, disc_u8)`."""
    fn = agent.act
    kwargs = _filter_kwargs(fn, {"deterministic": deterministic, "explore": not deterministic, "eval_mode": deterministic})
    out = fn(obs, **kwargs)
    if isinstance(out, dict):
        cont = out.get("cont", out.get("act_cont", out.get("continuous")))
        disc = out.get("disc", out.get("act_disc", out.get("destination")))
        return cont, disc.to(torch.uint8)
    cont, disc = out[0], out[1]
    return cont, disc.to(torch.uint8)


def extract_actor_weights_cpu(agent: Any) -> Dict[str, torch.Tensor]:
    """Extract only actor parameters (~2.1 MiB) to CPU for async GPU 1 eval."""
    if hasattr(agent, "actor_state_dict_cpu"):
        return agent.actor_state_dict_cpu()
    if hasattr(agent, "actor") and isinstance(agent.actor, nn.Module):
        return {k: v.detach().to("cpu", copy=True) for k, v in agent.actor.state_dict().items()}
    if hasattr(agent, "actors") and isinstance(agent.actors, nn.Module):
        return {k: v.detach().to("cpu", copy=True) for k, v in agent.actors.state_dict().items()}
    return {k: v.detach().to("cpu", copy=True) for k, v in agent.state_dict().items()}


def load_actor_weights(agent: Any, sd_cpu: Dict[str, torch.Tensor], device: torch.device) -> None:
    """Load actor parameters onto target eval device."""
    if hasattr(agent, "load_actor_state_dict"):
        agent.load_actor_state_dict(sd_cpu)
        return
    sd_dev = {k: v.to(device=device, non_blocking=True) for k, v in sd_cpu.items()}
    if hasattr(agent, "actor") and isinstance(agent.actor, nn.Module):
        agent.actor.load_state_dict(sd_dev, strict=False)
    elif hasattr(agent, "actors") and isinstance(agent.actors, nn.Module):
        agent.actors.load_state_dict(sd_dev, strict=False)
    else:
        agent.load_state_dict(sd_dev, strict=False)


# ---------------------------------------------------------------------------
# Ultra-Fast Vectorized GPU Eval (0 Host Syncs Inside Horizon Loop, 1 at End)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_vectorized(
    agent: Any,
    eval_env: Any,
    horizon: int,
    seed: int = 10_000,
) -> Dict[str, float]:
    """Run `E_eval` parallel episodes with ZERO `.item()` inside the horizon loop.

    Performs exactly ONE batched `.cpu().tolist()` sync after the horizon loop.
    """
    t0 = time.perf_counter()
    obs = eval_env.reset(seed=seed)
    device = obs.device
    num_envs = obs.shape[0]

    # GPU-resident accumulators (zero host syncs across the entire rollout).
    active_ep = torch.ones((num_envs,), dtype=torch.bool, device=device)
    ep_return = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_length = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_alive_uavs = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_gcs_tx = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_terminated = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    overflow_any = torch.zeros((), dtype=torch.float32, device=device)

    for _ in range(int(horizon)):
        cont, disc = agent_act(agent, obs, deterministic=True)
        _, reward, terminated, _truncated, done, info = eval_env.step(cont, disc)
        active_f = active_ep.to(torch.float32)

        ep_return.add_(reward * active_f)
        ep_length.add_(active_f)
        ep_alive_uavs.add_(info["alive_count"] * active_f)
        ep_gcs_tx.add_(info["gcs_tx_count"] * active_f)
        ep_terminated.add_(terminated.to(torch.float32) * active_f)
        overflow_any = torch.maximum(overflow_any, (info["overflow"] != 0).any().to(torch.float32))

        active_ep = active_ep & (~done.bool())
        obs = info["reset_obs"]

    # SINGLE host sync at the end of evaluation.
    summary_gpu = torch.stack(
        [
            ep_return.mean(),
            ep_return.std(unbiased=False),
            ep_length.mean(),
            (ep_alive_uavs / ep_length.clamp_min(1.0)).mean(),
            ep_gcs_tx.mean(),
            ep_terminated.mean(),
            overflow_any,
        ]
    )
    vals = summary_gpu.cpu().tolist()
    elapsed_s = max(time.perf_counter() - t0, 1e-9)
    return {
        "eval_return_mean": float(vals[0]),
        "eval_return_std": float(vals[1]),
        "eval_ep_len_mean": float(vals[2]),
        "eval_alive_uavs_mean": float(vals[3]),
        "eval_gcs_tx_mean": float(vals[4]),
        "eval_term_rate": float(vals[5]),
        "eval_overflow": float(vals[6]),
        "eval_envs": float(num_envs),
        "eval_wall_s": float(elapsed_s),
        "eval_sps": float(num_envs * horizon / elapsed_s),
    }


# ---------------------------------------------------------------------------
# Async GPU 1 Evaluation Worker (Mode B: train_plus_async_eval)
# ---------------------------------------------------------------------------
def _async_eval_worker(
    args_dict: Dict[str, Any],
    eval_device_str: str,
    weight_queue: mp.Queue,
    result_queue: mp.Queue,
) -> None:
    """Dedicated OS process on GPU 1 running non-blocking vectorized eval."""
    configure_strict_fp32()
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
        seed=int(args_dict["seed"]) + 10_000,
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
    )

    while True:
        item = weight_queue.get()
        if item is None:
            break
        # Drain stale snapshots so GPU 1 always evaluates the latest policy.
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
        )
        metrics["train_outer_step"] = float(step_idx)
        result_queue.put(metrics)


def _make_env(
    *,
    use_warp: bool,
    num_envs: int,
    obs_dim: int,
    cont_dim: int,
    disc_dim: int,
    horizon: int,
    device: torch.device,
    seed: int,
) -> Any:
    if use_warp:
        return WarpOneHopZeroSyncAdapter(
            num_envs=num_envs,
            device=device,
            seed=seed,
            horizon=horizon,
            learned_ack_power_v392=(cont_dim == 5),
        )
    return SyntheticNeighbor82Env(
        num_envs=num_envs,
        num_agents=NUM_AGENTS_DEFAULT,
        obs_dim=obs_dim,
        cont_dim=cont_dim,
        disc_dim=disc_dim,
        horizon=horizon,
        device=device,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Single-Process Training Loop (Used by single_gpu, Mode A child, Mode B GPU0)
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
    configure_strict_fp32()
    device = resolve_device(train_device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    env = _make_env(
        use_warp=bool(args.use_warp_world),
        num_envs=int(args.num_envs),
        obs_dim=int(args.obs_dim),
        cont_dim=int(args.cont_dim),
        disc_dim=int(args.disc_dim),
        horizon=int(args.horizon),
        device=device,
        seed=int(seed),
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
    )

    # Optional torch.compile(mode="reduce-overhead") + CUDA Graph step marker.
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

    # Optional async eval worker on GPU 1 (Mode B) or inline eval env on GPU 0.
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
            seed=int(seed) + 10_000,
        )

    # Warmup + main zero-sync training loop.
    obs = env.reset(seed=int(seed))
    outer_steps = int(args.outer_steps)
    warmup_outer = int(args.warmup_outer_steps)
    utd = int(args.utd)
    log_interval = max(1, int(args.log_interval))

    # GPU-resident telemetry accumulators (zero per-step .item() calls).
    acc_reward = torch.zeros((), dtype=torch.float32, device=device)
    acc_critic_loss = torch.zeros((), dtype=torch.float32, device=device)
    acc_actor_loss = torch.zeros((), dtype=torch.float32, device=device)
    acc_updates = 0
    total_updates = 0
    last_eval: Optional[Dict[str, float]] = None

    t_start = time.perf_counter()
    t_log = t_start

    try:
        for step in range(1, outer_steps + 1):
            cont, disc = agent_act(agent, obs, deterministic=False)
            next_obs, reward, terminated, truncated, done, info = env.step(cont, disc)
            replay_add_batch(replay, obs, next_obs, cont, disc, reward, terminated, truncated, done)
            obs = info["reset_obs"]
            acc_reward.add_(reward.mean())

            if step >= warmup_outer and len(replay) >= int(args.batch_size):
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

            # Periodic single-point telemetry sync.
            if step % log_interval == 0 or step == outer_steps:
                now = time.perf_counter()
                dt = max(now - t_log, 1e-9)
                denom_u = float(max(1, acc_updates))
                vals = torch.stack(
                    [
                        acc_reward / float(log_interval if step % log_interval == 0 else (step % log_interval)),
                        acc_critic_loss / denom_u,
                        acc_actor_loss / denom_u,
                    ]
                ).cpu().tolist()
                acc_reward.zero_()
                acc_critic_loss.zero_()
                acc_actor_loss.zero_()
                acc_updates = 0
                sps = (log_interval * int(args.num_envs)) / dt
                print(
                    f"[{args.algo.upper()} | {device} | seed={seed}] "
                    f"step={step}/{outer_steps} env_steps={step * args.num_envs:,} "
                    f"updates={total_updates:,} sps={sps:,.0f} "
                    f"rew={vals[0]:.4f} q_loss={vals[1]:.4f} pi_loss={vals[2]:.4f}",
                    flush=True,
                )
                t_log = now

            # Evaluation hook (inline or non-blocking async push to GPU 1).
            if int(args.eval_interval) > 0 and step % int(args.eval_interval) == 0:
                if weight_q is not None:
                    try:
                        weight_q.put_nowait((step, extract_actor_weights_cpu(agent)))
                    except queue.Full:
                        pass
                elif eval_env is not None:
                    last_eval = evaluate_vectorized(
                        agent, eval_env, horizon=int(args.eval_horizon), seed=int(seed) + 10_000
                    )
                    print(
                        f"  [EVAL inline step={step}] ret={last_eval['eval_return_mean']:.3f} "
                        f"+/-{last_eval['eval_return_std']:.3f} len={last_eval['eval_ep_len_mean']:.1f} "
                        f"sps={last_eval['eval_sps']:,.0f} ({last_eval['eval_wall_s']:.2f}s)",
                        flush=True,
                    )

            # Drain any completed async eval results from GPU 1 without blocking.
            if result_q is not None:
                while True:
                    try:
                        last_eval = result_q.get_nowait()
                        print(
                            f"  [EVAL async@{int(last_eval['train_outer_step'])}] "
                            f"ret={last_eval['eval_return_mean']:.3f} "
                            f"+/-{last_eval['eval_return_std']:.3f} "
                            f"sps={last_eval['eval_sps']:,.0f} ({last_eval['eval_wall_s']:.2f}s)",
                            flush=True,
                        )
                    except queue.Empty:
                        break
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
    total_env_steps = outer_steps * int(args.num_envs)
    return RunSummary(
        algo=args.algo,
        mode=args.mode,
        device=str(device),
        seed=int(seed),
        share_param=bool(args.share_param),
        num_envs=int(args.num_envs),
        outer_steps=outer_steps,
        total_env_steps=total_env_steps,
        total_updates=total_updates,
        wall_s=wall_s,
        env_sps=total_env_steps / wall_s,
        last_eval=last_eval,
    )


# ---------------------------------------------------------------------------
# Mode A Launcher: 2 Independent OS Processes Pinned to cuda:0 and cuda:1
# ---------------------------------------------------------------------------
def launch_dual_seed_mode(args: argparse.Namespace) -> int:
    """Spawn 2 isolated OS processes (CUDA_VISIBLE_DEVICES=0 and 1, 0 PCIe sync)."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError(
            f"--mode dual_seed requires >=2 CUDA GPUs, found {torch.cuda.device_count() if torch.cuda.is_available() else 0}."
        )

    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--algo",
        args.algo,
        "--share-param" if args.share_param else "--independent-param",
        "--num-envs",
        str(args.num_envs),
        "--replay-steps-per-env",
        str(args.replay_steps_per_env),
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
        "--log-interval",
        str(args.log_interval),
        "--mode",
        "single_gpu",
        "--device",
        "cuda:0",
    ]
    if args.compile:
        base_cmd.append("--compile")
    if args.use_warp_world:
        base_cmd.append("--use-warp-world")

    seeds = [int(args.seed), int(args.seed2)]
    procs = []
    for gpu_idx, seed in enumerate(seeds):
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        cmd = base_cmd + ["--seed", str(seed)]
        print(f"[Mode A dual_seed] Launching GPU {gpu_idx} (seed={seed})", flush=True)
        procs.append(subprocess.Popen(cmd, env=env_vars))

    rcs = [p.wait() for p in procs]
    return 0 if all(rc == 0 for rc in rcs) else 1


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kaggle 2xT4 Strict-FP32 Zero-Sync Training & Vectorized GPU Eval Launcher"
    )
    p.add_argument("--algo", choices=("matd3", "masac"), default="matd3")
    param_grp = p.add_mutually_exclusive_group()
    param_grp.add_argument("--share-param", dest="share_param", action="store_true", default=True)
    param_grp.add_argument("--independent-param", dest="share_param", action="store_false")

    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--replay-steps-per-env", type=int, default=977)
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
    p.add_argument("--log-interval", type=int, default=25)

    p.add_argument(
        "--mode",
        choices=("dual_seed", "train_plus_async_eval", "single_gpu"),
        default="single_gpu",
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--eval-device", type=str, default="cuda:1")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--seed2", type=int, default=45)
    p.add_argument("--compile", action="store_true", help="Wrap update step with torch.compile(mode='reduce-overhead').")
    p.add_argument("--use-warp-world", action="store_true", help="Use WarpOneHopZeroSyncAdapter instead of SyntheticNeighbor82Env.")
    p.add_argument("--self-test", action="store_true", help="Run fast smoke benchmark using SyntheticNeighbor82Env.")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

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

    if args.mode == "dual_seed":
        return launch_dual_seed_mode(args)

    async_dev = args.eval_device if args.mode == "train_plus_async_eval" else None
    if async_dev is not None and (not torch.cuda.is_available() or torch.cuda.device_count() < 2):
        raise RuntimeError("--mode train_plus_async_eval requires >=2 CUDA GPUs.")

    summary = run_training_process(args, train_device_str=args.device, seed=args.seed, async_eval_device_str=async_dev)
    print(json.dumps(summary.__dict__, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
