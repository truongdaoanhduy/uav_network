"""Canonical strict-FP32, zero-sync MATD3 baseline (BenchMARL MADDPG + TD3 + FastTD3).

Architecture locked by Adjudicators 2C & 3C:
- Pure IEEE-754 FP32 (no FP16/AMP).
- Supports both ``share_param=True`` (shared actor + shared twin critic) and
  ``share_param=False`` (batched ``torch.bmm`` independent actors & twin critics with
  ZERO Python loops over ``N`` agents).
- Supports pure continuous (``disc_dim=0``) and Neighbor82 hybrid (``cont_dim=4 or 5``,
  ``disc_dim=8``) action spaces:
  * Safe masked ST-Gumbel-Softmax (add Gumbel noise / tau FIRST, THEN mask with -inf).
  * Deterministic masked argmax for target discrete actions (no noisy Gumbel in target).
  * Pure box tanh by default (``project_xy=False``) matching TD3/MATD3/SAC & BenchMARL.
  * Full alive-masking: dead agents output zero flight, ``P_min = -1.0`` RF power, and
    ``SILENT (0)`` route, and are masked out of actor loss.
- Clipped double-Q target using ``terminated`` ONLY (never ``truncated``).
- Unified critic loss ``MSE(Q1, y) + MSE(Q2, y)``, ``critic.requires_grad_(False)`` inside
  ``try...finally`` during actor updates, ``torch._foreach_*`` Polyak EMA,
  ``Adam(..., fused=is_cuda)``, ``zero_grad(set_to_none=True)``, zero ``.item()`` in
  ``update()``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32
from baselines_clean.categorical_mask_v418 import masked_logits_v418


def masked_st_gumbel_softmax(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    tau: float = 1.0,
    add_gumbel_noise: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Safe FP32 straight-through masked Gumbel-Softmax.

    Adds Gumbel noise and divides by ``tau`` BEFORE masking invalid entries with ``-inf``
    so noise never leaks into invalid slots.

    Returns:
        ``(y_st, idx)`` where ``y_st`` is straight-through one-hot FP32 ``(..., D)`` and
        ``idx`` is ``int64`` argmax indices ``(...,)``.
    """
    if not math.isfinite(float(tau)) or float(tau) <= 0.0:
        raise ValueError(f"Gumbel-Softmax tau must be finite and > 0, got {tau}")
    logits_f32 = logits.to(dtype=torch.float32)
    if add_gumbel_noise:
        u = torch.rand_like(logits_f32).clamp_(1e-6, 1.0 - 1e-6)
        g = -torch.log(-torch.log(u))
        scores = (logits_f32 + g) / float(tau)
    else:
        scores = logits_f32 / float(tau)

    masked_scores = masked_logits_v418(scores, valid_mask)
    y_soft = F.softmax(masked_scores, dim=-1)
    idx = masked_scores.argmax(dim=-1)
    y_hard = F.one_hot(idx, logits_f32.shape[-1]).to(dtype=torch.float32)
    y_st = y_hard - y_soft.detach() + y_soft
    return y_st, idx


class Neighbor82ActionAdapter:
    """Unified differentiable action adapter for Neighbor82 hybrid and continuous spaces.

    Handles:
    - Alive mask extraction (``obs[..., alive_obs_idx] > 0.5`` or explicit override).
    - Valid discrete destination mask extraction (``obs[..., -disc_dim:] > 0.5`` & alive,
      with slot ``0`` / ``SILENT`` always valid).
    - Differentiable XY unit-disk projection (optional; enabled by default for MATD3).
    - Optional RF power-cap linear compression for ``continuous[..., motion_dim:]``.
    - Dead-agent canonicalization: zero flight (``0.0``), minimum RF power (``-1.0`` for
      all RF channels ``[motion_dim:]``), and ``SILENT`` (``0`` / one-hot ``e_0``).
    """

    def __init__(
        self,
        *,
        cont_dim: int,
        disc_dim: int = 8,
        motion_dim: int = 2,
        alive_obs_idx: Optional[int] = 9,
        project_xy: bool = False,
        power_cap_w: float = 0.1,
        p_min_w: float = 0.025,
        p_max_w: float = 0.1,  # Same physical range as the canonical 3RF world.
        silent_idx: int = 0,
        fixed_rf_power_w: Optional[Sequence[Optional[float]]] = None,
    ) -> None:
        self.cont_dim = int(cont_dim)
        self.disc_dim = int(disc_dim)
        self.motion_dim = min(int(motion_dim), self.cont_dim)
        self.alive_obs_idx = alive_obs_idx
        self.project_xy = bool(project_xy)
        self.silent_idx = int(silent_idx)

        if not (0. <= float(p_min_w) < float(p_max_w)
                and float(p_min_w) <= float(power_cap_w) <= float(p_max_w)):
            raise ValueError('Invalid power cap/range: require 0 <= min <= cap <= max and min < max')
        denom = float(p_max_w - p_min_w)
        self.power_scale = float(power_cap_w - p_min_w) / denom
        radio_channels=self.cont_dim-self.motion_dim
        if fixed_rf_power_w is None:
            fixed_rf_power_w=(None,)*radio_channels
        if len(fixed_rf_power_w)!=radio_channels:
            raise ValueError('fixed RF channels must match cont_dim-motion_dim')
        fixed_normalized=[]
        for w in fixed_rf_power_w:
            if w is not None:
                if not math.isfinite(float(w)) or not float(p_min_w)<=float(w)<=float(power_cap_w):
                    raise ValueError('fixed power outside valid RF cap/range')
                fixed_normalized.append(2.*(float(w)-float(p_min_w))/denom-1.)
            else:
                fixed_normalized.append(None)
        self.fixed_rf_normalized=tuple(fixed_normalized)
        self.learned_cont_mask=tuple([True]*self.motion_dim+[x is None for x in fixed_normalized])

    def get_alive_mask(
        self,
        obs: torch.Tensor,
        alive_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return ``(..., N)`` boolean alive mask."""
        if alive_mask is not None:
            return alive_mask.to(device=obs.device, dtype=torch.bool)
        if self.alive_obs_idx is not None:
            return obs[..., self.alive_obs_idx] > 0.5
        return torch.ones(obs.shape[:-1], dtype=torch.bool, device=obs.device)

    def get_valid_disc_mask(
        self,
        obs: torch.Tensor,
        alive_mask: torch.Tensor,
        valid_disc_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return ``(..., N, disc_dim)`` boolean valid route mask (SILENT always valid)."""
        if self.disc_dim <= 0:
            raise ValueError("get_valid_disc_mask called when disc_dim == 0.")
        if valid_disc_mask is not None:
            mask = valid_disc_mask.to(device=obs.device, dtype=torch.bool).clone()
        else:
            mask = (obs[..., -self.disc_dim :] > 0.5).clone()
        mask = mask & alive_mask.unsqueeze(-1)
        mask[..., self.silent_idx] = True
        return mask

    def apply_continuous(
        self,
        raw_cont: torch.Tensor,
        alive_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Project XY (if enabled), compress RF power cap, and mask dead agents."""
        if self.cont_dim == 0:
            return raw_cont[..., :0]
        x = raw_cont.clamp(-1.0, 1.0)
        parts = []

        if self.motion_dim > 0:
            xy = x[..., : self.motion_dim]
            if self.project_xy and self.motion_dim >= 2:
                xy2 = xy[..., :2]
                # Safe differentiable L2 norm (non-zero denominator at origin)
                norm = torch.sqrt((xy2 * xy2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
                xy2 = xy2 / norm.clamp_min(1.0)
                if self.motion_dim > 2:
                    xy = torch.cat([xy2, xy[..., 2:]], dim=-1)
                else:
                    xy = xy2
            xy = torch.where(alive_mask.unsqueeze(-1), xy, torch.zeros_like(xy))
            parts.append(xy)

        if self.cont_dim > self.motion_dim:
            rf = x[..., self.motion_dim :]
            if abs(self.power_scale - 1.0) > 1e-6:
                rf = -1.0 + (rf + 1.0) * self.power_scale
            if any(v is not None for v in self.fixed_rf_normalized):
                rf=torch.stack([rf[...,i] if v is None else torch.full_like(rf[...,i],v)
                                for i,v in enumerate(self.fixed_rf_normalized)],dim=-1)
            rf = torch.where(alive_mask.unsqueeze(-1), rf, torch.full_like(rf, -1.0))
            parts.append(rf)

        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    def apply_discrete_dead_mask(
        self,
        disc_oh: torch.Tensor,
        disc_idx: torch.Tensor,
        alive_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Force dead agents to SILENT (both one-hot and index)."""
        silent_idx = torch.full_like(disc_idx, self.silent_idx)
        silent_oh = F.one_hot(silent_idx, self.disc_dim).to(dtype=disc_oh.dtype)
        out_oh = torch.where(alive_mask.unsqueeze(-1), disc_oh, silent_oh)
        out_idx = torch.where(alive_mask, disc_idx, silent_idx)
        return out_oh, out_idx


class _BatchedLinear(nn.Module):
    """Batched independent linear layer for ``K`` networks via a single ``torch.bmm``."""

    def __init__(self, num_nets: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.num_nets = int(num_nets)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(num_nets, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(num_nets, 1, out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Match PyTorch nn.Linear Kaiming uniform initialization per network
        bound_w = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound_w, bound_w)
        nn.init.uniform_(self.bias, -bound_w, bound_w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (K, B, in_features) -> (K, B, out_features)
        return torch.bmm(x, self.weight) + self.bias


class _SharedMLP(nn.Module):
    """Standard FP32 MLP with ReLU activations."""

    def __init__(self, in_dim: int, hidden_dims: Sequence[int], out_dim: int) -> None:
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _BatchedEnsembleMLP(nn.Module):
    """``K`` independent FP32 MLPs evaluated simultaneously with ``torch.bmm``."""

    def __init__(
        self, num_nets: int, in_dim: int, hidden_dims: Sequence[int], out_dim: int
    ) -> None:
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(_BatchedLinear(num_nets, prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(_BatchedLinear(num_nets, prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (K, B, in_dim) -> (K, B, out_dim)
        return self.net(x)


class _MATD3Actor(nn.Module):
    """Unified shared or batched-independent MATD3 actor."""

    def __init__(
        self,
        *,
        num_agents: int,
        obs_dim: int,
        cont_dim: int,
        disc_dim: int,
        hidden_dims: Sequence[int],
        share_actor: bool,
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.cont_dim = int(cont_dim)
        self.disc_dim = int(disc_dim)
        self.share_actor = bool(share_actor)
        out_dim = self.cont_dim + self.disc_dim

        if self.share_actor:
            self.mlp: nn.Module = _SharedMLP(obs_dim + num_agents, hidden_dims, out_dim)
            self.register_buffer("_agent_eye", torch.eye(num_agents, dtype=torch.float32))
        else:
            self.mlp = _BatchedEnsembleMLP(num_agents, obs_dim, hidden_dims, out_dim)

    def forward(self, obs: torch.Tensor, *, return_preactivation: bool = False):
        """Forward pass.

        Args:
            obs: ``(B, N, obs_dim)`` FP32.

        Returns:
            ``(cont_tanh, disc_logits)`` where ``cont_tanh`` is ``(B, N, cont_dim)`` in
            ``[-1, 1]`` and ``disc_logits`` is ``(B, N, disc_dim)`` or ``None``.
        """
        bsz, n_ag, _ = obs.shape
        if self.share_actor:
            ids = self._agent_eye.unsqueeze(0).expand(bsz, -1, -1)
            inp = torch.cat([obs, ids], dim=-1).reshape(bsz * n_ag, -1)
            raw = self.mlp(inp).reshape(bsz, n_ag, -1)
        else:
            # (B, N, O) -> (N, B, O) -> bmm -> (N, B, out) -> (B, N, out)
            raw = self.mlp(obs.transpose(0, 1).contiguous()).transpose(0, 1)

        cont_tanh = torch.tanh(raw[..., : self.cont_dim])
        disc_logits = raw[..., self.cont_dim :] if self.disc_dim > 0 else None
        if return_preactivation:return cont_tanh, disc_logits, raw[..., :self.cont_dim]
        return cont_tanh, disc_logits


class _TwinCentralizedCritic(nn.Module):
    """Unified shared or batched-independent twin centralized critic (Q1, Q2)."""

    def __init__(
        self,
        *,
        num_agents: int,
        q_in_dim: int,
        hidden_dims: Sequence[int],
        share_critic: bool,
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.q_in_dim = int(q_in_dim)
        self.share_critic = bool(share_critic)

        if self.share_critic:
            self.q1: nn.Module = _SharedMLP(q_in_dim, hidden_dims, 1)
            self.q2: nn.Module = _SharedMLP(q_in_dim, hidden_dims, 1)
        else:
            self.q1 = _BatchedEnsembleMLP(num_agents, q_in_dim, hidden_dims, 1)
            self.q2 = _BatchedEnsembleMLP(num_agents, q_in_dim, hidden_dims, 1)

    def forward(self, q_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate both critics.

        - If ``share_critic=True``: ``q_in`` is ``(B, q_in_dim)`` -> returns ``(B,), (B,)``.
        - If ``share_critic=False``: ``q_in`` is ``(B, q_in_dim)`` (broadcast across ``N``)
          or ``(N, B, q_in_dim)`` -> returns ``(B, N), (B, N)``.
        """
        if self.share_critic:
            return self.q1(q_in).squeeze(-1), self.q2(q_in).squeeze(-1)

        if q_in.ndim == 2:
            x = q_in.unsqueeze(0).expand(self.num_agents, -1, -1).contiguous()
        else:
            x = q_in
        q1_out = self.q1(x).squeeze(-1).transpose(0, 1)  # (B, N)
        q2_out = self.q2(x).squeeze(-1).transpose(0, 1)  # (B, N)
        return q1_out, q2_out

    def q1_forward(self, q_in: torch.Tensor) -> torch.Tensor:
        """Evaluate Q1 only (used for MATD3 actor gradient)."""
        if self.share_critic:
            return self.q1(q_in).squeeze(-1)
        if q_in.ndim == 2:
            x = q_in.unsqueeze(0).expand(self.num_agents, -1, -1).contiguous()
        else:
            x = q_in
        return self.q1(x).squeeze(-1).transpose(0, 1)  # (B, N)


def _foreach_polyak_update(
    target_params: Sequence[torch.Tensor],
    source_params: Sequence[torch.Tensor],
    tau: float,
    active: Optional[torch.Tensor] = None,
) -> None:
    """Polyak target update, branchless masked option for inactive agent slices.

    Unmasked path keeps torch._foreach_* fast path. Masked path must preserve
    exact target value for inactive UAVs instead of advancing EMA spuriously.
    """
    with torch.no_grad():
        if active is None:
            torch._foreach_mul_(target_params, 1.0 - float(tau))
            torch._foreach_add_(target_params, source_params, alpha=float(tau))
            return
        for target,source in zip(target_params,source_params):
            mask=(active.view(active.shape[0],*([1]*(target.ndim-1)))
                  if active.ndim else active)
            target.copy_(torch.where(mask,target.lerp(source,float(tau)),target))


def _clip_grad_norm_batched_or_global(
    params: Sequence[nn.Parameter],
    max_norm: float,
    *,
    per_agent_dim0: bool,
    num_agents: int,
) -> Optional[torch.Tensor]:
    """Zero-sync FP32 gradient clipping (per-agent along dim 0 for bmm ensembles)."""
    if max_norm <= 0.0:
        return
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return

    def _safe_l2(x: torch.Tensor, dim: Optional[int] = None) -> torch.Tensor:
        s = (x.abs().amax(dim=dim, keepdim=True) if dim is not None else x.abs().amax()).clamp_min(1.0)
        return torch.linalg.vector_norm(x / s, dim=dim) * (s.squeeze(dim) if dim is not None else s)

    if not per_agent_dim0:
        # Branchless global norm clip using BLAS-style scaled L2 norm (overflow-safe, zero host sync)
        total_norm = _safe_l2(torch.stack([_safe_l2(g) for g in grads]))
        scale = (float(max_norm) / total_norm.clamp_min(1e-6)).clamp_max(1.0)
        torch._foreach_mul_(grads, scale)
        return total_norm

    # Independent per-agent norm clip along axis 0 (prevents 1/sqrt(N) dilution)
    per_agent_norm = _safe_l2(
        torch.stack([_safe_l2(g.reshape(num_agents, -1), dim=1) for g in grads]),
        dim=0,
    )
    scales = (float(max_norm) / per_agent_norm.clamp_min(1e-6)).clamp_max(1.0)
    for g in grads:
        view_shape = [num_agents] + [1] * (g.ndim - 1)
        g.mul_(scales.view(*view_shape))
    return per_agent_norm



__all__=[k for k in globals() if not k.startswith('__')]
