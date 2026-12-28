"""V426 Python/PyTorch AoI reward shaping (Option B1) and CCLR LLM reward loader.

Implements:
  1. Option B1 (Native Xue-2026 Eq. 15 Bounded Blackout AoI):
         r_aoi(t) = -w_aoi * (1 / K) * sum_{u=1..K} I[alive_u] * norm_u(t)
     where norm_u(t) = min(1, theta_u(t) * dt_s / theta_f_s) in [0, 1].
     When w_aoi == 0.0 and llm_reward_fn is None, returns ctx.base_reward
     unchanged (bit-exact V425 identity).
  2. CCLR dynamic Python reward loader (Wang & Gu, IEEE IoTJ 2025, Eq. 27-28):
     safely loads ``compute_reward_delta(ctx: EnvRewardContext) -> torch.Tensor``
     with strict shape, finiteness, and magnitude bounds—requiring zero edits
     to NVIDIA Warp ``@wp.kernel`` files and zero JIT recompilation.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import torch

from baselines_clean.cclr_env_context_v426 import EnvRewardContext

RewardDeltaFn = Callable[[EnvRewardContext], torch.Tensor]


@torch.no_grad()
def compute_b1_aoi_penalty(ctx: EnvRewardContext, *, w_aoi: float) -> torch.Tensor:
    """Compute Xue-2026 bounded blackout AoI penalty (Option B1), shape ``(N,)``."""
    w = float(w_aoi)
    if not math.isfinite(w) or w < 0.0:
        raise ValueError(f'w_aoi must be finite and >= 0.0, got {w_aoi!r}')
    if w == 0.0:
        return torch.zeros_like(ctx.base_reward)
    masked = torch.where(
        ctx.alive_mask,
        torch.clamp(ctx.blackout_staleness_norm, 0.0, 1.0),
        torch.zeros_like(ctx.blackout_staleness_norm),
    )
    fleet_staleness = masked.sum(dim=-1) / float(max(int(ctx.num_agents), 1))
    return (-w * fleet_staleness).to(dtype=ctx.base_reward.dtype)


@torch.no_grad()
def apply_reward_shaping_v426(
    ctx: EnvRewardContext,
    *,
    w_aoi: float = 0.0,
    llm_reward_fn: RewardDeltaFn | None = None,
    max_abs_delta: float = 100.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply B1 AoI penalty or validated LLM reward delta to ``ctx.base_reward``."""
    w = float(w_aoi)
    if not math.isfinite(w) or w < 0.0:
        raise ValueError(f'w_aoi must be finite and >= 0.0, got {w_aoi!r}')
    if isinstance(max_abs_delta, bool):
        raise ValueError(f'max_abs_delta must be finite and >= 0.0, got {max_abs_delta!r}')
    bound = float(max_abs_delta)
    if not math.isfinite(bound) or bound < 0.0:
        raise ValueError(f'max_abs_delta must be finite and >= 0.0, got {max_abs_delta!r}')
    if llm_reward_fn is None and w == 0.0:
        return ctx.base_reward, torch.zeros_like(ctx.base_reward)

    if llm_reward_fn is not None:
        raw_delta = llm_reward_fn(ctx)
        if not isinstance(raw_delta, torch.Tensor):
            raise ValueError(f'LLM reward function must return torch.Tensor, got {type(raw_delta).__name__}')
        if tuple(raw_delta.shape) != tuple(ctx.base_reward.shape):
            raise ValueError(
                f'LLM reward delta shape {tuple(raw_delta.shape)} does not match '
                f'base_reward shape {tuple(ctx.base_reward.shape)}'
            )
        delta = raw_delta.detach().to(device=ctx.base_reward.device, dtype=ctx.base_reward.dtype)
        if not bool(torch.isfinite(delta).all()):
            raise ValueError('LLM reward delta contains non-finite (NaN/Inf) values')
        if bound > 0.0:
            delta = torch.clamp(delta, -bound, bound)
    else:
        delta = compute_b1_aoi_penalty(ctx, w_aoi=w)

    return ctx.base_reward + delta, delta


def load_llm_reward_fn(
    source: str | Path,
    *,
    func_name: str = 'compute_reward_delta',
) -> RewardDeltaFn:
    """Compile and load a CCLR-style pure-Python reward function from file or source text."""
    if isinstance(source, Path):
        code = source.read_text(encoding='utf8')
        origin = str(source)
    else:
        code = str(source)
        origin = '<cclr_llm_reward>'

    safe_builtins = {
        'abs': abs,
        'bool': bool,
        'float': float,
        'int': int,
        'len': len,
        'max': max,
        'min': min,
        'range': range,
        'sum': sum,
        '__import__': __import__,
    }
    namespace: dict[str, object] = {
        '__builtins__': safe_builtins,
        'torch': torch,
        'math': math,
        'EnvRewardContext': EnvRewardContext,
    }
    exec(compile(code, origin, 'exec'), namespace)
    fn = namespace.get(func_name)
    if not callable(fn):
        raise ValueError(f'Callable {func_name!r} not found in {origin}')
    return fn
