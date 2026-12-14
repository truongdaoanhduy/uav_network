#!/usr/bin/env python3
"""Kaggle 2×T4 FP32 research architecture — CPU-verified, CUDA parity pending.

- Mode A: dual independent seeds/processes pinned to CUDA_VISIBLE_DEVICES 0/1.
- Mode B: train GPU0 and asynchronous evaluator GPU1 (unmeasured on hardware).
- Real V394 Neighbor82 Warp is the default; synthetic requires --self-test.
- Default E=1024, T=977 (1,000,448 replay slots), B=2048, q_cap=200.
- Code attempts shared Warp/PyTorch stream, device-only reward and diagnostics.
- IMPORTANT: full zero host-sync, full CUDA PHY/MAC parity, 2×T4 throughput,
  model convergence, VRAM headroom and held-out *policy* PDR are not proven.
  Track1 D5-02 host readbacks and Warp internals still require profiler audit.
- FP32 strict; no AMP, FP16, BF16, TF32. Policy-only checkpoints aren't
  exact restorable training sessions without World/replay/RNG state.
"""
from __future__ import annotations
from contextlib import nullcontext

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
P_MAX_W: float = 0.100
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
# Shared environment implementations keep this compatibility entrypoint on
# the same reset, RF validation, stream and energy contracts as production.
from baselines_clean.unified_e2e_train_eval_2xt4 import (
    SyntheticNeighbor82Env, WarpOneHopZeroSyncAdapter,
)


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
    from baselines_clean.gpu_ring_replay_1m_fp32 import GpuRingReplayFP32
    return GpuRingReplayFP32(
        num_envs=num_envs,time_capacity=steps_per_env,num_agents=num_agents,
        obs_dim=obs_dim,cont_dim=cont_dim,disc_dim=disc_dim,
        boundary_capacity=max(num_envs,32768),device=device)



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
    if algo.lower()=='matd3':
        from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32 as cls
    elif algo.lower()=='masac':
        from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32 as cls
    else:
        raise ValueError(f'Unsupported --algo {algo!r}; expected matd3/masac')
    return cls(num_agents=num_agents,obs_dim=obs_dim,cont_dim=cont_dim,
               disc_dim=disc_dim,share_param=share_param,device=device,
               p_min_w=P_MIN_W,p_max_w=P_MAX_W,power_cap_w=P_MAX_W)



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
            obs_schema_v404=("v404_92d_xue_zhang" if obs_dim==92 else "v395_91d"),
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



__all__=[k for k in globals() if not k.startswith('__')]
