"""Single-launch NVIDIA Warp FP32 GAE kernel on CUDA with exact PyTorch CPU fallback.

Eliminates O(T) serial Python/CUDA kernel-launch overhead on Kaggle T4 (sm_75)
by running a single coalesced Warp kernel across all (env, agent) streams in
registers, with exact handling of:
  - terminated (true terminal -> zero bootstrap, zero carry)
  - truncated / stagger_mask (timeout or phase reset -> V(nxt) bootstrap, zero carry)
  - rollout boundary t == T - 1 -> V(nxt) bootstrap when not terminated
"""
from __future__ import annotations

import math
from typing import Tuple

import torch

_WARP_MOD = None
_GAE_KERNEL = None


def _get_warp_gae_kernel():
    global _WARP_MOD, _GAE_KERNEL
    if _GAE_KERNEL is not None:
        return _WARP_MOD, _GAE_KERNEL
    import warp as wp
    wp.init()

    @wp.kernel
    def _gae_reverse_scan_fp32(
        rewards: wp.array2d(dtype=wp.float32),
        values: wp.array2d(dtype=wp.float32),
        bootstrap_values: wp.array2d(dtype=wp.float32),
        terminated: wp.array2d(dtype=wp.float32),
        truncated: wp.array2d(dtype=wp.float32),
        advantages: wp.array2d(dtype=wp.float32),
        returns: wp.array2d(dtype=wp.float32),
        horizon: wp.int32,
        gamma: wp.float32,
        gae_lambda: wp.float32,
    ):
        idx = wp.tid()
        gae = wp.float32(0.0)
        gl = gamma * gae_lambda
        for rev in range(horizon):
            t = horizon - 1 - rev
            r_t = rewards[t, idx]
            v_t = values[t, idx]
            term_t = terminated[t, idx]
            trunc_t = truncated[t, idx]
            non_term = wp.float32(1.0) - term_t
            done_t = wp.min(wp.float32(1.0), term_t + trunc_t)
            non_done = wp.float32(1.0) - done_t
            next_v = bootstrap_values[t, idx]
            if t < horizon - 1 and non_done > wp.float32(0.5):
                next_v = values[t + 1, idx]
            delta = r_t + gamma * non_term * next_v - v_t
            gae = delta + gl * non_done * gae
            advantages[t, idx] = gae
            returns[t, idx] = gae + v_t

    _WARP_MOD = wp
    _GAE_KERNEL = _gae_reverse_scan_fp32
    return _WARP_MOD, _GAE_KERNEL


def _validate_gae_inputs(
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> Tuple[int, Tuple[int, ...]]:
    if rewards.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (T, N) or 3D (T, N, A) tensors, got shape {tuple(rewards.shape)}")
    shape = tuple(rewards.shape)
    for name, tensor in (
        ("values", values),
        ("bootstrap_values", bootstrap_values),
        ("terminated", terminated),
        ("truncated", truncated),
    ):
        if tuple(tensor.shape) != shape:
            raise ValueError(f"GAE input {name} shape {tuple(tensor.shape)} != rewards shape {shape}")
    if shape[0] < 1:
        raise ValueError("GAE horizon T must be >= 1")
    if not (math.isfinite(gamma) and 0.0 <= gamma <= 1.0):
        raise ValueError(f"Invalid gamma: {gamma}")
    if not (math.isfinite(gae_lambda) and 0.0 <= gae_lambda <= 1.0):
        raise ValueError(f"Invalid gae_lambda: {gae_lambda}")
    return int(shape[0]), shape


@torch.no_grad()
def compute_gae_torch_v426(
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference strict-FP32 PyTorch reverse-scan GAE (CPU fallback & parity oracle)."""
    horizon, orig_shape = _validate_gae_inputs(
        rewards, values, bootstrap_values, terminated, truncated, float(gamma), float(gae_lambda)
    )
    r = rewards.to(dtype=torch.float32)
    v = values.to(dtype=torch.float32)
    b = bootstrap_values.to(dtype=torch.float32)
    term = terminated.to(dtype=torch.float32)
    trunc = truncated.to(dtype=torch.float32)
    done = (term + trunc).clamp_max(1.0)
    non_term = 1.0 - term
    non_done = 1.0 - done

    advantages = torch.empty_like(r)
    gae = torch.zeros(orig_shape[1:], dtype=torch.float32, device=r.device)
    g = float(gamma)
    gl = float(gamma) * float(gae_lambda)
    for t in range(horizon - 1, -1, -1):
        if t < horizon - 1:
            next_v = torch.where(non_done[t] > 0.5, v[t + 1], b[t])
        else:
            next_v = b[t]
        delta = r[t] + g * non_term[t] * next_v - v[t]
        gae = delta + gl * non_done[t] * gae
        advantages[t] = gae
    returns = advantages + v
    return advantages, returns


@torch.no_grad()
def compute_gae_v426(
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    use_warp: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 GAE via single-launch Warp kernel on CUDA, PyTorch on CPU."""
    horizon, orig_shape = _validate_gae_inputs(
        rewards, values, bootstrap_values, terminated, truncated, float(gamma), float(gae_lambda)
    )
    if not use_warp or rewards.device.type != "cuda":
        return compute_gae_torch_v426(
            rewards, values, bootstrap_values, terminated, truncated,
            gamma=gamma, gae_lambda=gae_lambda,
        )

    wp, kernel = _get_warp_gae_kernel()
    m = int(math.prod(orig_shape[1:]))
    r2 = rewards.to(dtype=torch.float32).contiguous().view(horizon, m)
    v2 = values.to(dtype=torch.float32).contiguous().view(horizon, m)
    b2 = bootstrap_values.to(dtype=torch.float32).contiguous().view(horizon, m)
    term2 = terminated.to(dtype=torch.float32).contiguous().view(horizon, m)
    trunc2 = truncated.to(dtype=torch.float32).contiguous().view(horizon, m)
    adv2 = torch.empty((horizon, m), dtype=torch.float32, device=rewards.device)
    ret2 = torch.empty((horizon, m), dtype=torch.float32, device=rewards.device)

    wp_dev = wp.device_from_torch(rewards.device)
    with wp.ScopedStream(wp.stream_from_torch(rewards.device)):
        wp.launch(
            kernel,
            dim=m,
            inputs=[
                wp.from_torch(r2, dtype=wp.float32),
                wp.from_torch(v2, dtype=wp.float32),
                wp.from_torch(b2, dtype=wp.float32),
                wp.from_torch(term2, dtype=wp.float32),
                wp.from_torch(trunc2, dtype=wp.float32),
                wp.from_torch(adv2, dtype=wp.float32),
                wp.from_torch(ret2, dtype=wp.float32),
                horizon,
                float(gamma),
                float(gae_lambda),
            ],
            device=wp_dev,
        )
    return adv2.view(orig_shape), ret2.view(orig_shape)


__all__ = ["compute_gae_v426", "compute_gae_torch_v426"]
