"""GPU-native active-agent guards for distributional SimbaV2 / FlashSAC learners.

A zero loss is not enough to freeze Adam momentum or Polyak targets. This file
reuses Track2's per-agent device-maskable FP32 Adam, only normalizes
hyperspherical weights on active ensemble slices, provides exact zero-drift
Cauchy-Schwarz continuous head projection, and provides deterministic chunked
C51 Cramér projection with zero CUDA ``scatter_add_`` / ``atomicAdd``.
No Tensor.bool()/item().

CUDA throughput was NOT benchmarked. The unfused mask-aware optimizer may be
slower than the original fused Adam; correctness takes precedence on CPU.
"""
from __future__ import annotations

from typing import Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from baselines_clean.matd3_benchmarl_fp32 import _foreach_polyak_update


@torch.no_grad()
def clip_grad_norm_twin_ensemble_(
    params: Sequence[nn.Parameter], max_norm: float, num_agents: int
) -> None:
    """Clip each agent's twin critics together in a ``(2*N, ...)`` ensemble.

    The leading axis stores all Q1 agents followed by all Q2 agents. A global
    norm would let unrelated agents' losses change this agent's update.
    All reductions and scaling remain on device.
    """
    if max_norm <= 0.0:
        return
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    total_sq = torch.zeros(num_agents, dtype=torch.float32, device=grads[0].device)
    for grad in grads:
        if grad.shape[0] != 2 * num_agents:
            raise ValueError("twin critic gradient must have leading dimension 2*N")
        total_sq.add_(grad.reshape(2, num_agents, -1).square().sum(dim=(0, 2)))
    scales = (float(max_norm) / total_sq.sqrt().clamp_min(1e-6)).clamp_max(1.0)
    ensemble_scales = scales.repeat(2)
    for grad in grads:
        grad.mul_(ensemble_scales.reshape(-1, *([1] * (grad.ndim - 1))))


@torch.no_grad()
def normalize_active_hyperdense_weights_(model: torch.nn.Module, active: torch.Tensor) -> None:
    """Normalize only currently active shared or independent net weights.

    Shared normalizer receives scalar device bool. Independent receives K bools.
    Nothing else needs weight normalization: Scaler and output heads are
    unrestricted as in the original SimbaV2-adapted architecture.
    """
    # Local import avoids import cycle with FastMATD3SimbaV2FP32 module.
    from baselines_clean.fast_matd3_simbav2_fp32 import HyperDense, _BatchedHyperDense
    if active.dtype != torch.bool:
        raise TypeError('active mask must be bool')
    for m in model.modules():
        if isinstance(m, HyperDense):
            if active.ndim != 0:
                raise ValueError('shared HyperDense requires scalar active mask')
            w = m.weight
            norm = torch.linalg.vector_norm(w, dim=-1, keepdim=True).clamp_min(1e-8)
            w.copy_(torch.where(active, w/norm, w))
        elif isinstance(m, _BatchedHyperDense):
            if active.ndim != 1 or active.shape[0] != m.num_nets:
                raise ValueError('independent HyperDense active mask shape mismatch')
            w = m.weight
            norm = torch.linalg.vector_norm(w, dim=1, keepdim=True).clamp_min(1e-8)
            w.copy_(torch.where(active.view(-1,1,1), w/norm, w))


@torch.no_grad()
def project_active_cont_head_(
    head: nn.Module,
    cont_dim: int,
    max_bound: float,
    active_mask: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Enforce exact Cauchy-Schwarz bound ``||w_i||_2 + |b_i| <= max_bound`` on continuous head rows.

    Operates ONLY on continuous output channels ``[:cont_dim]``, leaving discrete
    routing logits untouched. Supports both:
    - Shared ``nn.Linear``: ``weight`` ``(out, H)``, ``bias`` ``(out,)`` (or ``None``).
    - Independent ``_BatchedOutputLinear``: ``weight`` ``(K, H, out)``, ``bias``
      ``(K, 1, out)`` or ``(K, out)`` (or ``None``).

    Masked by ``active_mask`` for exact zero dead-agent drift. Returns a zero-sync
    0-D ``int64`` tensor counting triggered active head projections.
    """
    device = head.weight.device
    c = int(cont_dim)
    r = float(max_bound)
    if r <= 0.0 or c <= 0:
        return torch.zeros((), dtype=torch.int64, device=device)

    if isinstance(head, nn.Linear):
        if active_mask is None:
            active = torch.ones((), dtype=torch.bool, device=device)
        else:
            if active_mask.dtype != torch.bool:
                raise TypeError("active_mask must be bool")
            if active_mask.numel() != 1:
                raise ValueError("shared nn.Linear head requires scalar active_mask")
            active = active_mask.reshape(())

        w = head.weight[:c, :]  # (C, H)
        w_norm = torch.linalg.vector_norm(w, ord=2, dim=-1)  # (C,)
        if head.bias is not None:
            b = head.bias[:c]  # (C,)
            total = w_norm + b.abs()
        else:
            b = None
            total = w_norm

        scale = (r / total.clamp_min(eps)).clamp_max(1.0)  # (C,)
        eff_scale = torch.where(active, scale, torch.ones_like(scale))
        w.copy_(w * eff_scale.unsqueeze(-1))
        if b is not None:
            b.copy_(b * eff_scale)

        activated = (active & (scale < 1.0).any()).to(dtype=torch.int64)
        return activated

    # Independent batched output head: weight (K, H, out), bias (K, 1, out) or (K, out)
    if not hasattr(head, "weight") or head.weight.ndim != 3:
        raise TypeError(f"Unsupported head module for project_active_cont_head_: {type(head)!r}")

    num_nets = head.weight.shape[0]
    if active_mask is None:
        active = torch.ones((num_nets,), dtype=torch.bool, device=device)
    else:
        if active_mask.dtype != torch.bool:
            raise TypeError("active_mask must be bool")
        if active_mask.ndim != 1 or active_mask.shape[0] != num_nets:
            raise ValueError(
                f"independent head active_mask shape mismatch: expected ({num_nets},), got {tuple(active_mask.shape)}"
            )
        active = active_mask

    w = head.weight[:, :, :c]  # (K, H, C)
    w_norm = torch.linalg.vector_norm(w, ord=2, dim=1)  # (K, C)
    has_bias = getattr(head, "bias", None) is not None
    if has_bias:
        b_full = head.bias
        if b_full.ndim == 3:
            b = b_full[:, :, :c]  # (K, 1, C)
            b_abs = b.squeeze(1).abs()  # (K, C)
        elif b_full.ndim == 2:
            b = b_full[:, :c]  # (K, C)
            b_abs = b.abs()  # (K, C)
        else:
            raise ValueError(f"Unexpected batched head bias ndim={b_full.ndim}")
        total = w_norm + b_abs
    else:
        b = None
        total = w_norm

    scale = (r / total.clamp_min(eps)).clamp_max(1.0)  # (K, C)
    eff_scale = torch.where(active.unsqueeze(-1), scale, torch.ones_like(scale))  # (K, C)
    w.copy_(w * eff_scale.unsqueeze(1))
    if b is not None:
        if b.ndim == 3:
            b.copy_(b * eff_scale.unsqueeze(1))
        else:
            b.copy_(b * eff_scale)

    activated = (active & (scale < 1.0).any(dim=-1)).to(dtype=torch.int64).sum()
    return activated


def c51_categorical_projection_deterministic(
    next_probs: torch.Tensor,
    rewards: torch.Tensor,
    not_done: torch.Tensor,
    gamma: float,
    support: torch.Tensor,
    v_min: float,
    v_max: float,
    chunk_size: int = 1024,
    *,
    entropy_term: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact deterministic strict-FP32 C51 Cramér projection via chunked ``F.one_hot`` + ``bmm``.

    Avoids scatter-based accumulation. CUDA determinism still requires the
    runtime's deterministic/cuBLAS settings and hardware validation. PyTorch
    2.7 also supplies a deterministic CUDA scatter_add_ implementation when
    deterministic algorithms are enabled; this alternative is not proof of a
    prior run's divergence cause. One-hot tensors require O(chunk_size*M*M)
    temporary storage; CPU oracle tests cover mass transport and endpoints.
    """
    num_atoms = int(support.shape[0])
    delta_z = (float(v_max) - float(v_min)) / float(num_atoms - 1)

    batch_shape = next_probs.shape[:-1]
    flat_probs = next_probs.reshape(-1, num_atoms).to(dtype=torch.float32)
    flat_rew = torch.broadcast_to(rewards, batch_shape).reshape(-1, 1).to(dtype=torch.float32)
    flat_not_term = torch.broadcast_to(not_done, batch_shape).reshape(-1, 1).to(dtype=torch.float32)
    sup = support.to(dtype=torch.float32).unsqueeze(0)

    if entropy_term is not None:
        flat_ent = torch.broadcast_to(entropy_term, batch_shape).reshape(-1, 1).to(dtype=torch.float32)
        shifted = sup - flat_ent
    else:
        shifted = sup

    tz = (flat_rew + float(gamma) * flat_not_term * shifted).clamp(float(v_min), float(v_max))
    b = (tz - float(v_min)) / delta_z
    l = b.floor().to(dtype=torch.int64).clamp(0, num_atoms - 1)
    u = b.ceil().to(dtype=torch.int64).clamp(0, num_atoms - 1)

    u_weight = b - l.to(dtype=torch.float32)
    l_weight = 1.0 - u_weight

    wl = flat_probs * l_weight
    wu = flat_probs * u_weight

    n_rows = flat_probs.shape[0]
    step = max(1, int(chunk_size))
    proj = torch.empty_like(flat_probs)
    for start in range(0, n_rows, step):
        end = min(start + step, n_rows)
        oh_l = F.one_hot(l[start:end], num_atoms).to(dtype=torch.float32)
        oh_u = F.one_hot(u[start:end], num_atoms).to(dtype=torch.float32)
        proj[start:end] = (
            torch.bmm(wl[start:end].unsqueeze(1), oh_l)
            + torch.bmm(wu[start:end].unsqueeze(1), oh_u)
        ).squeeze(1)

    return proj.reshape_as(next_probs)


@torch.no_grad()
def polyak_active_distributional_(targets: Sequence[torch.Tensor],
                                  sources: Sequence[torch.Tensor],
                                  tau: float, active: torch.Tensor) -> None:
    """Exact freeze on inactive nets, including shared and Flash twin ensemble."""
    _foreach_polyak_update(targets, sources, tau, active=active)
