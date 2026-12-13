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

    if device.type=='cuda' and bool(args.use_warp_world):
        from audit.track3.t4_fp32_memory_preflight_v395 import (
            estimate_track3_fp32,require_free_vram)
        if (args.disc_dim!=8 or args.cont_dim not in (4,5) or
                args.obs_dim not in ((90,) if args.cont_dim==4 else (91,92))):
            raise ValueError('Production Neighbor82 expects obs90/cont4 or obs91/92/cont5 with disc8')
        estimate=estimate_track3_fp32(envs=args.num_envs,T=args.replay_steps_per_env,
            batch=args.batch_size,obs_dim=args.obs_dim,cont_dim=args.cont_dim,q_cap=200)
        preflight=require_free_vram(estimate,str(device))
        print('[VRAM preflight, NECESSARY not proof of fit]',preflight,flush=True)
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
    acc_invalid = torch.zeros((),dtype=torch.bool,device=device)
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
            # Device-only health flag; GPU host inspection once at log boundary.
            acc_invalid |= ((info['overflow']!=0).any() | (~torch.isfinite(reward)).any())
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
                        acc_invalid.to(torch.float32),
                    ]
                ).cpu().tolist()
                if vals[3]!=0.0:
                    raise RuntimeError('Invalid GPU Warp episode: MAC overflow or nonfinite reward; refuse training result')
                acc_invalid.zero_()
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
    if args.checkpoint_dir is not None:
        out=Path(args.checkpoint_dir)
        out.mkdir(parents=True,exist_ok=True)
        tag=f'{args.algo}_seed{seed}_E{args.num_envs}_T{args.replay_steps_per_env}_{device.type}'
        model_file=out/f'{tag}_policy_optimizer.pt'
        if model_file.exists():raise FileExistsError(f'Refuse overwrite: {model_file}')
        agent.save(model_file)
        meta=dict(schema='V394_TRACK3_POLICY_ONLY',algo=args.algo,seed=seed,
                  device=str(device),replay_not_saved=True,world_not_saved=True,
                  exact_resume_supported=False,experimental_gpu_unverified=(device.type=='cuda'),
                  envs=args.num_envs,replay_T=args.replay_steps_per_env,batch=args.batch_size,
                  completed_outer_steps=outer_steps,completed_updates=total_updates,
                  source_mode=('real_neighbor82' if args.use_warp_world else 'synthetic_self_test'))
        (out/f'{tag}_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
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
    if args.checkpoint_dir is not None:
        base_cmd.extend(['--checkpoint-dir',str(args.checkpoint_dir)])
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
        description="Kaggle 2xT4 FP32 Neighbor82 training (CUDA parity/profiling pending)"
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
        default="dual_seed",
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--eval-device", type=str, default="cuda:1")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--seed2", type=int, default=45)
    p.add_argument("--compile", action="store_true", help="Experimental torch.compile; CUDA graph not tested on T4.")
    p.add_argument('--checkpoint-dir',type=Path,default=None,
        help='Write model + optimizer only at successful end (no replay/world exact resume).')
    world_group=p.add_mutually_exclusive_group()
    world_group.add_argument("--use-warp-world",dest="use_warp_world",action="store_true",default=True,
        help="Use real V394 Neighbor82 Warp simulator (production default).")
    world_group.add_argument("--synthetic-self-test",dest="use_warp_world",action="store_false",
        help="Synthetic environment for correctness smoke ONLY; never research training.")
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

    if not args.use_warp_world and not args.self_test:
        parser.error('Synthetic environment requires --self-test; cannot report research training results')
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
