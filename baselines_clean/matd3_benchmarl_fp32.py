"""Canonical strict-FP32, zero-sync MATD3 baseline (BenchMARL MADDPG + TD3 + FastTD3).

Architecture locked by Adjudicators 2C & 3C:
- Pure IEEE-754 FP32 (no FP16/AMP).
- Supports both ``share_param=True`` (shared actor + shared twin critic) and
  ``share_param=False`` (batched ``torch.bmm`` independent actors & twin critics with
  ZERO Python loops over ``N`` agents).
- Supports pure continuous (``disc_dim=0``) and Neighbor82 hybrid (``cont_dim=4 or 5``,
  ``disc_dim=8``) action spaces:
  * Safe masked ST-Gumbel-Softmax (add Gumbel noise / tau FIRST, THEN mask with -1e9).
  * Deterministic masked argmax for target discrete actions (no noisy Gumbel in target).
  * Optional differentiable XY unit-disk projection (``project_xy=True`` by default).
  * Full alive-masking: dead agents output zero flight, ``P_min = -1.0`` RF power, and
    ``SILENT (0)`` route, and are masked out of actor loss.
- Clipped double-Q target using ``terminated`` ONLY (never ``truncated``).
- Unified critic loss ``MSE(Q1, y) + MSE(Q2, y)``, ``critic.requires_grad_(False)`` inside
  ``try...finally`` during actor updates, ``torch._foreach_*`` Polyak EMA,
  ``ZeroDriftMaskedAdamFP32``, ``zero_grad(set_to_none=True)``, zero ``.item()`` in
  ``update()``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import torch
from baselines_clean.checkpoint_contract_fp32 import (
    actor_contract, validate_actor_snapshot, validate_native_checkpoint,
)
import torch.nn as nn
import torch.nn.functional as F
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32
from baselines_clean.actor_feature_norm_fp32 import normalize_actor_features

try:
    from .normalization_fp32 import (
        EmpiricalObsNormalizerFP32,
        ReturnScaledRewardNormalizerFP32,
    )
except ImportError:
    from normalization_fp32 import (
        EmpiricalObsNormalizerFP32,
        ReturnScaledRewardNormalizerFP32,
    )


def masked_st_gumbel_softmax(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    tau: float = 1.0,
    add_gumbel_noise: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Safe FP32 straight-through masked Gumbel-Softmax.

    Adds Gumbel noise and divides by ``tau`` BEFORE masking invalid entries with ``-1e9``
    so noise never leaks into invalid slots.

    Returns:
        ``(y_st, idx)`` where ``y_st`` is straight-through one-hot FP32 ``(..., D)`` and
        ``idx`` is ``int64`` argmax indices ``(...,)``.
    """
    logits_f32 = logits.to(dtype=torch.float32)
    if add_gumbel_noise:
        u = torch.rand_like(logits_f32).clamp_(1e-6, 1.0 - 1e-6)
        g = -torch.log(-torch.log(u))
        scores = (logits_f32 + g) / float(tau)
    else:
        scores = logits_f32 / float(tau)

    masked_scores = scores.masked_fill(~valid_mask, -1e9)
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
        project_xy: bool = True,
        power_cap_w: float = 0.5,
        p_min_w: float = 0.025,
        p_max_w: float = 0.5,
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
        self.learned_cont_mask=tuple([True]*self.motion_dim+[x is None and self.power_scale > 0.0 for x in fixed_normalized])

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


class _BatchedLayerNormFP32(nn.Module):
    """Per-network independent LayerNorm over last dim for batched ``(K, B, D)`` tensors.

    Parameters ``weight`` and ``bias`` have shape ``(K, 1, D)`` (dim 0 = ``num_nets``)
    so ``ZeroDriftMaskedAdamFP32`` and per-agent clipping/Polyak preserve exact 0.0
    dead-agent drift with zero cross-agent coupling.
    """

    def __init__(self, num_nets: int, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_nets = int(num_nets)
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones((self.num_nets, 1, self.dim), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros((self.num_nets, 1, self.dim), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (K, B, D)
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class _SharedMLP(nn.Module):
    """Standard FP32 MLP with ReLU activations and optional post-Linear LayerNorm."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        *,
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            if use_layer_norm:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _BatchedEnsembleMLP(nn.Module):
    """``K`` independent FP32 MLPs evaluated simultaneously with ``torch.bmm``."""

    def __init__(
        self,
        num_nets: int,
        in_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        *,
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(_BatchedLinear(num_nets, prev, h))
            if use_layer_norm:
                layers.append(_BatchedLayerNormFP32(num_nets, h))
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
        actor_feature_norm: bool = False,
        use_layer_norm: bool = False,
        small_head_init: bool = False,
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.cont_dim = int(cont_dim)
        self.disc_dim = int(disc_dim)
        self.share_actor = bool(share_actor)
        out_dim = self.cont_dim + self.disc_dim

        if self.share_actor:
            self.mlp: nn.Module = _SharedMLP(
                obs_dim + num_agents, hidden_dims, out_dim, use_layer_norm=use_layer_norm
            )
            self.register_buffer("_agent_eye", torch.eye(num_agents, dtype=torch.float32))
        else:
            self.mlp = _BatchedEnsembleMLP(
                num_agents, obs_dim, hidden_dims, out_dim, use_layer_norm=use_layer_norm
            )
        if small_head_init:
            final_layer = self.mlp.net[-1]
            nn.init.uniform_(final_layer.weight, -3e-3, 3e-3)
            nn.init.zeros_(final_layer.bias)
        if actor_feature_norm:
            normalize_actor_features(self.mlp)

    def forward(
        self, obs: torch.Tensor, *, return_pre_tanh: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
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

        pre_tanh = raw[..., : self.cont_dim]
        cont_tanh = torch.tanh(pre_tanh)
        disc_logits = raw[..., self.cont_dim :] if self.disc_dim > 0 else None
        if return_pre_tanh:
            return cont_tanh, disc_logits, pre_tanh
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
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.q_in_dim = int(q_in_dim)
        self.share_critic = bool(share_critic)

        if self.share_critic:
            self.q1: nn.Module = _SharedMLP(
                q_in_dim, hidden_dims, 1, use_layer_norm=use_layer_norm
            )
            self.q2: nn.Module = _SharedMLP(
                q_in_dim, hidden_dims, 1, use_layer_norm=use_layer_norm
            )
        else:
            self.q1 = _BatchedEnsembleMLP(
                num_agents, q_in_dim, hidden_dims, 1, use_layer_norm=use_layer_norm
            )
            self.q2 = _BatchedEnsembleMLP(
                num_agents, q_in_dim, hidden_dims, 1, use_layer_norm=use_layer_norm
            )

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
) -> None:
    """Zero-sync FP32 gradient clipping (per-agent along dim 0 for bmm ensembles)."""
    if max_norm <= 0.0:
        return
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return

    if not per_agent_dim0:
        # Branchless global norm clip (avoids host sync from clip_grad_norm_ .item())
        total_sq = torch.zeros((), dtype=torch.float32, device=grads[0].device)
        for g in grads:
            total_sq = total_sq + g.square().sum()
        scale = (float(max_norm) / torch.sqrt(total_sq).clamp_min(1e-6)).clamp_max(1.0)
        torch._foreach_mul_(grads, scale)
        return

    # Independent per-agent norm clip along axis 0 (prevents 1/sqrt(N) dilution)
    per_agent_sq = torch.zeros((num_agents,), dtype=torch.float32, device=grads[0].device)
    for g in grads:
        per_agent_sq = per_agent_sq + g.reshape(num_agents, -1).square().sum(dim=1)
    scales = (float(max_norm) / torch.sqrt(per_agent_sq).clamp_min(1e-6)).clamp_max(1.0)
    for g in grads:
        view_shape = [num_agents] + [1] * (g.ndim - 1)
        g.mul_(scales.view(*view_shape))


_MATD3_PRESET_DEFAULTS: Dict[str, Dict[str, object]] = {
    "vanilla": {
        "use_layer_norm": False,
        "use_obs_norm": False,
        "use_reward_norm": False,
        "critic_warmup_updates": 0,
        "small_head_init": False,
        "pre_tanh_l2_weight": 0.0,
        "pre_tanh_deadzone_tau": 0.0,
    },
    "q1_layernorm": {
        "use_layer_norm": True,
        "use_obs_norm": True,
        "use_reward_norm": True,
        "critic_warmup_updates": 100,
        "small_head_init": True,
        "pre_tanh_l2_weight": 1e-3,
        "pre_tanh_deadzone_tau": 2.0,
    },
}


@dataclass
class MATD3Config:
    """Configuration for ``CanonicalMATD3FP32``."""

    num_agents: int = 6
    obs_dim: int = 90
    cont_dim: int = 4
    disc_dim: int = 8
    privileged_dim: int = 0
    hidden_dims: Tuple[int, ...] = (256, 256)
    share_param: bool = True
    share_actor: Optional[bool] = None
    share_critic: Optional[bool] = None
    counterfactual_actor: bool = False
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    policy_delay: int = 2
    expl_noise: float = 0.1
    target_policy_noise: float = 0.2
    noise_clip: float = 0.5
    gumbel_tau: float = 1.0
    grad_clip_norm: float = 10.0
    # Preset: "vanilla" (exact V398 backward-compatible defaults) or "q1_layernorm".
    preset: str = "vanilla"
    use_layer_norm: Optional[bool] = None
    use_obs_norm: Optional[bool] = None
    use_reward_norm: Optional[bool] = None
    critic_warmup_updates: Optional[int] = None
    small_head_init: Optional[bool] = None
    # Optional actor pre-activation L2 penalty. 0 keeps the original MATD3
    # baseline exactly unchanged; positive coefficients require real ablations.
    pre_tanh_l2_weight: Optional[float] = None
    pre_tanh_deadzone_tau: Optional[float] = None
    obs_norm_eps: float = 1e-2
    obs_norm_clip: float = 10.0
    reward_norm_g_max: float = 10.0
    reward_norm_eps: float = 1e-8
    num_envs: int = 1024
    actor_feature_norm: bool = False
    motion_dim: int = 2
    alive_obs_idx: Optional[int] = 9
    project_xy: bool = True
    power_cap_w: float = 0.5
    p_min_w: float = 0.025
    p_max_w: float = 0.5
    silent_idx: int = 0
    fixed_rf_power_w: Optional[Tuple[Optional[float], ...]] = None

    def __post_init__(self) -> None:
        if self.preset not in _MATD3_PRESET_DEFAULTS:
            raise ValueError(
                f"preset must be one of {tuple(_MATD3_PRESET_DEFAULTS)}, got {self.preset!r}"
            )
        defaults = _MATD3_PRESET_DEFAULTS[self.preset]
        for field_name, default_val in defaults.items():
            if getattr(self, field_name) is None:
                setattr(self, field_name, default_val)
        if not isinstance(self.use_layer_norm, bool):
            raise ValueError("use_layer_norm must be a bool")
        if not isinstance(self.use_obs_norm, bool):
            raise ValueError("use_obs_norm must be a bool")
        if not isinstance(self.use_reward_norm, bool):
            raise ValueError("use_reward_norm must be a bool")
        if not isinstance(self.small_head_init, bool):
            raise ValueError("small_head_init must be a bool")
        if isinstance(self.critic_warmup_updates, bool) or int(self.critic_warmup_updates) < 0:
            raise ValueError("critic_warmup_updates must be a non-negative int")
        self.critic_warmup_updates = int(self.critic_warmup_updates)
        if not math.isfinite(float(self.pre_tanh_l2_weight)) or float(self.pre_tanh_l2_weight) < 0.0:
            raise ValueError("pre_tanh_l2_weight must be finite and nonnegative")
        self.pre_tanh_l2_weight = float(self.pre_tanh_l2_weight)
        if not math.isfinite(float(self.pre_tanh_deadzone_tau)) or float(self.pre_tanh_deadzone_tau) < 0.0:
            raise ValueError("pre_tanh_deadzone_tau must be finite and nonnegative")
        self.pre_tanh_deadzone_tau = float(self.pre_tanh_deadzone_tau)


class CanonicalMATD3FP32(nn.Module):
    """Canonical strict-FP32, zero-sync MATD3 learner (BenchMARL + TD3 + FastTD3)."""

    def __init__(
        self,
        config: Optional[MATD3Config] = None,
        *,
        device: Union[str, torch.device] = "cuda",
        **kwargs,
    ) -> None:
        super().__init__()
        if config is None:
            config = MATD3Config(**kwargs)
        elif kwargs:
            merged = asdict(config)
            merged.update(kwargs)
            config = MATD3Config(**merged)

        if not isinstance(config.actor_feature_norm, bool):
            raise ValueError("actor_feature_norm must be a bool")
        self.cfg = config
        self.device = torch.device(device)
        self.num_agents = int(config.num_agents)
        self.obs_dim = int(config.obs_dim)
        self.cont_dim = int(config.cont_dim)
        self.disc_dim = int(config.disc_dim)
        self.privileged_dim = int(config.privileged_dim)
        self.share_actor = (
            bool(config.share_param)
            if config.share_actor is None
            else bool(config.share_actor)
        )
        self.share_critic = (
            bool(config.share_param)
            if config.share_critic is None
            else bool(config.share_critic)
        )

        self.adapter = Neighbor82ActionAdapter(
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            motion_dim=config.motion_dim,
            alive_obs_idx=config.alive_obs_idx,
            project_xy=config.project_xy,
            power_cap_w=config.power_cap_w,
            p_min_w=config.p_min_w,
            p_max_w=config.p_max_w,
            silent_idx=config.silent_idx,
            fixed_rf_power_w=config.fixed_rf_power_w,
        )

        # Do not penalize inactive/fixed RF axes whose policy logits are
        # physically overridden by the action adapter.
        self.register_buffer("_pre_tanh_learned_mask",
            torch.tensor(self.adapter.learned_cont_mask, dtype=torch.float32),
            persistent=False)
        self.act_dim_per_agent = self.cont_dim + self.disc_dim
        self.state_dim = self.num_agents * self.obs_dim + self.privileged_dim
        self.q_in_dim = self.state_dim + self.num_agents * self.act_dim_per_agent

        self.obs_norm: Optional[EmpiricalObsNormalizerFP32] = (
            EmpiricalObsNormalizerFP32(
                self.obs_dim,
                eps=config.obs_norm_eps,
                clip=config.obs_norm_clip,
                device=self.device,
            )
            if config.use_obs_norm
            else None
        )
        self.rew_norm: Optional[ReturnScaledRewardNormalizerFP32] = (
            ReturnScaledRewardNormalizerFP32(
                num_envs=config.num_envs,
                gamma=config.gamma,
                g_max=config.reward_norm_g_max,
                eps=config.reward_norm_eps,
                device=self.device,
            )
            if config.use_reward_norm
            else None
        )

        self.actor = _MATD3Actor(
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            hidden_dims=config.hidden_dims,
            share_actor=self.share_actor,
            actor_feature_norm=config.actor_feature_norm,
            use_layer_norm=bool(config.use_layer_norm),
            small_head_init=bool(config.small_head_init),
        )
        self.target_actor = copy.deepcopy(self.actor)
        self.target_actor.requires_grad_(False)

        self.critic = _TwinCentralizedCritic(
            num_agents=self.num_agents,
            q_in_dim=self.q_in_dim,
            hidden_dims=config.hidden_dims,
            share_critic=self.share_critic,
            use_layer_norm=bool(config.use_layer_norm),
        )
        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)

        self.to(device=self.device, dtype=torch.float32)

        # Track2: Adam with independent per-agent steps; a dead actor must not
        # drift via optimizer momentum after previously active batches.
        self.actor_opt = ZeroDriftMaskedAdamFP32(
            self.actor.parameters(),lr=float(config.actor_lr),
            num_agents=(0 if self.share_actor else self.num_agents))
        self.critic_opt = ZeroDriftMaskedAdamFP32(
            self.critic.parameters(),lr=float(config.critic_lr),
            num_agents=(0 if self.share_critic else self.num_agents))

        # Cached parameter tuples for zero-overhead _foreach_* EMA
        self._actor_params = tuple(self.actor.parameters())
        self._target_actor_params = tuple(self.target_actor.parameters())
        self._critic_params = tuple(self.critic.parameters())
        self._target_critic_params = tuple(self.target_critic.parameters())

        self.register_buffer(
            "_agent_mask_eye",
            torch.eye(self.num_agents, dtype=torch.bool, device=self.device),
        )
        pending_shape = () if self.share_critic else (self.num_agents,)
        self.register_buffer(
            "_pending_critic_mask",
            torch.zeros(pending_shape, dtype=torch.bool, device=self.device),
        )
        self.update_steps: int = 0

    @torch.no_grad()
    def update_normalizers(
        self,
        obs: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        *,
        alive_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Update observation & return-scaled reward normalizers on GPU (zero syncs)."""
        if self.obs_norm is not None:
            obs_f32 = obs.to(device=self.device, dtype=torch.float32)
            alive = self.adapter.get_alive_mask(obs_f32, alive_mask)
            self.obs_norm.update(obs_f32, mask=alive)
        if self.rew_norm is not None:
            self.rew_norm.update(reward, done)

    def _norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if self.obs_norm is not None and self.cfg.use_obs_norm:
            return self.obs_norm.normalize(obs)
        return obs

    @torch.no_grad()
    def _actor_cont_head_norm(self) -> torch.Tensor:
        """Mean Cauchy-Schwarz row norm (||w_k||_2 + |b_k|) of continuous actor head."""
        if hasattr(self.actor, "cont_head_bound_norm"):
            return self.actor.cont_head_bound_norm()
        head = self.actor.mlp.net[-1]
        c = self.cont_dim
        if self.share_actor:
            w = head.weight[:c]
            b = head.bias[:c]
            return (torch.linalg.vector_norm(w, ord=2, dim=-1) + b.abs()).mean()
        w = head.weight[:, :, :c]
        b = head.bias[:, :, :c].squeeze(1)
        return (torch.linalg.vector_norm(w, ord=2, dim=1) + b.abs()).mean()

    def _build_state(
        self, obs: torch.Tensor, privileged: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        flat_obs = obs.reshape(obs.shape[0], -1)
        if self.privileged_dim > 0:
            if privileged is None:
                raise ValueError("privileged tensor required when privileged_dim > 0.")
            return torch.cat([flat_obs, privileged], dim=-1)
        return flat_obs

    def _pack_joint_action(
        self, act_cont: torch.Tensor, act_disc_oh: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if self.disc_dim > 0:
            assert act_disc_oh is not None
            joint = torch.cat([act_cont, act_disc_oh], dim=-1)
        else:
            joint = act_cont
        return joint.reshape(act_cont.shape[0], -1)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        *,
        explore: bool = True,
        noise_scale: Optional[Union[float, torch.Tensor]] = None,
        alive_mask: Optional[torch.Tensor] = None,
        valid_disc_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Select actions for a batch of environments ``(B, N, obs_dim)`` with zero syncs.

        Returns:
            ``(act_cont, act_disc_idx)`` where ``act_cont`` is ``(B, N, cont_dim)`` FP32
            and ``act_disc_idx`` is ``(B, N)`` ``uint8`` (or ``None`` if ``disc_dim == 0``).
        """
        obs_f32 = obs.to(device=self.device, dtype=torch.float32)
        alive = self.adapter.get_alive_mask(obs_f32, alive_mask)
        obs_norm = self._norm_obs(obs_f32)
        cont_raw, disc_logits = self.actor(obs_norm)

        if explore:
            scale = self.cfg.expl_noise if noise_scale is None else noise_scale
            if isinstance(scale, torch.Tensor):
                scale_t = scale.to(device=self.device, dtype=torch.float32)
                while scale_t.ndim < cont_raw.ndim:
                    scale_t = scale_t.unsqueeze(-1)
                cont_raw = (cont_raw + torch.randn_like(cont_raw) * scale_t).clamp(-1.0, 1.0)
            elif float(scale) > 0.0:
                cont_raw = (cont_raw + torch.randn_like(cont_raw) * float(scale)).clamp(-1.0, 1.0)

        act_cont = self.adapter.apply_continuous(cont_raw, alive)

        if self.disc_dim == 0:
            return act_cont, None

        assert disc_logits is not None
        valid_disc = self.adapter.get_valid_disc_mask(obs_f32, alive, valid_disc_mask)
        y_st, idx = masked_st_gumbel_softmax(
            disc_logits,
            valid_disc,
            tau=self.cfg.gumbel_tau,
            add_gumbel_noise=explore,
        )
        _, idx = self.adapter.apply_discrete_dead_mask(y_st, idx, alive)
        return act_cont, idx.to(dtype=torch.uint8)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Perform one strict-FP32, zero-sync MATD3 update step.

        Returns a dict of detached 0-D GPU scalar tensors (zero ``.item()`` syncs).
        """
        obs = batch["obs"].to(dtype=torch.float32)
        next_obs = batch["next_obs"].to(dtype=torch.float32)
        act_cont = batch["act_cont"].to(dtype=torch.float32)
        reward = batch["reward"].to(dtype=torch.float32)
        terminated = batch["terminated"].to(dtype=torch.float32)
        valid_sample = batch.get("valid_mask", None)
        priv = batch.get("privileged", None)
        next_priv = batch.get("next_privileged", None)

        bsz = obs.shape[0]
        # Masks MUST be extracted from RAW unnormalized observations.
        alive = self.adapter.get_alive_mask(obs, batch.get("alive_mask", None))
        next_alive = self.adapter.get_alive_mask(next_obs, batch.get("next_alive_mask", None))
        # A replay time-row may be valid while every UAV in it is retired.
        # Independent CTDE critics must freeze only their own dead slices.
        valid_agent = alive & (valid_sample.to(torch.bool).unsqueeze(-1)
                               if valid_sample is not None else torch.ones_like(alive))
        valid_world = valid_agent.any(dim=-1)
        critic_mask = valid_world.any() if self.share_critic else valid_agent.any(dim=0)

        obs_norm = self._norm_obs(obs)
        next_obs_norm = self._norm_obs(next_obs)
        reward_eff = self.rew_norm.scale(reward) if self.rew_norm is not None and self.cfg.use_reward_norm else reward

        if self.disc_dim > 0:
            act_disc_idx = batch["act_disc"].to(dtype=torch.int64)
            act_disc_oh = F.one_hot(act_disc_idx, self.disc_dim).to(dtype=torch.float32)
        else:
            act_disc_oh = None

        state = self._build_state(obs_norm, priv)
        next_state = self._build_state(next_obs_norm, next_priv)
        replay_joint_act = self._pack_joint_action(act_cont, act_disc_oh)

        # ---- 1. Critic Update (every step) ----
        with torch.no_grad():
            next_cont_raw, next_disc_logits = self.target_actor(next_obs_norm)
            noise = (
                torch.randn_like(next_cont_raw) * float(self.cfg.target_policy_noise)
            ).clamp(-float(self.cfg.noise_clip), float(self.cfg.noise_clip))
            next_cont = self.adapter.apply_continuous(
                (next_cont_raw + noise).clamp(-1.0, 1.0), next_alive
            )

            if self.disc_dim > 0:
                assert next_disc_logits is not None
                next_valid_disc = self.adapter.get_valid_disc_mask(
                    next_obs, next_alive, batch.get("next_valid_disc_mask", None)
                )
                # Deterministic masked argmax (zero Gumbel noise in Bellman target)
                masked_next_logits = next_disc_logits.masked_fill(~next_valid_disc, -1e9)
                next_idx = masked_next_logits.argmax(dim=-1)
                next_oh = F.one_hot(next_idx, self.disc_dim).to(dtype=torch.float32)
                next_oh, _ = self.adapter.apply_discrete_dead_mask(next_oh, next_idx, next_alive)
            else:
                next_oh = None

            next_joint_act = self._pack_joint_action(next_cont, next_oh)
            next_q_in = torch.cat([next_state, next_joint_act], dim=-1)
            tq1, tq2 = self.target_critic(next_q_in)
            target_q = torch.minimum(tq1, tq2)

            # Terminated ONLY (never truncated)
            not_term = 1.0 - terminated
            if not self.share_critic:
                if reward_eff.ndim == 1:
                    rew_t = reward_eff.unsqueeze(-1)
                else:
                    rew_t = reward_eff
                not_term_t = not_term.unsqueeze(-1)
            else:
                rew_t = reward_eff.mean(dim=-1) if reward_eff.ndim == 2 else reward_eff
                not_term_t = not_term

            y = rew_t + float(self.cfg.gamma) * not_term_t * target_q

        q_in = torch.cat([state, replay_joint_act], dim=-1)
        q1, q2 = self.critic(q_in)

        w = (valid_world if self.share_critic else valid_agent).to(torch.float32)
        err1 = (q1 - y).square()
        err2 = (q2 - y).square()
        if self.share_critic:
            denom = w.sum().clamp_min(1.0)
            loss_q1 = (w * err1).sum() / denom
            loss_q2 = (w * err2).sum() / denom
            critic_loss = loss_q1 + loss_q2
        else:
            # S2-03: normalize each independent critic over its own valid batch rows
            denom_per_agent = w.sum(dim=0).clamp_min(1.0)
            critic_loss = (((w * err1).sum(dim=0) + (w * err2).sum(dim=0)) / denom_per_agent).sum()

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        _clip_grad_norm_batched_or_global(
            self._critic_params,
            self.cfg.grad_clip_norm,
            per_agent_dim0=not self.share_critic,
            num_agents=self.num_agents,
        )
        self.critic_opt.step(critic_mask)
        # S2-04 (T2-19): accumulate active critic mask across policy_delay steps
        self._pending_critic_mask |= critic_mask

        self.update_steps += 1
        actor_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        pre_tanh_l2_penalty = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_diagnostics_count = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_sat95 = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_sat99 = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_tanh_grad_mean = torch.zeros((), dtype=torch.float32, device=self.device)

        # ---- 2. Delayed Actor & Polyak Target Update ----
        if self.update_steps % int(self.cfg.policy_delay) == 0:
            if self.update_steps > int(self.cfg.critic_warmup_updates):
                self.critic.requires_grad_(False)
                try:
                    pi_cont_raw, pi_disc_logits, pre_tanh_logits = self.actor(
                        obs_norm, return_pre_tanh=True
                    )
                    pi_cont = self.adapter.apply_continuous(pi_cont_raw, alive)

                    if self.disc_dim > 0:
                        assert pi_disc_logits is not None
                        valid_disc = self.adapter.get_valid_disc_mask(
                            obs, alive, batch.get("valid_disc_mask", None)
                        )
                        pi_oh, pi_idx = masked_st_gumbel_softmax(
                            pi_disc_logits,
                            valid_disc,
                            tau=self.cfg.gumbel_tau,
                            add_gumbel_noise=True,
                        )
                        pi_oh, _ = self.adapter.apply_discrete_dead_mask(pi_oh, pi_idx, alive)
                        pi_act_per_agent = torch.cat([pi_cont, pi_oh], dim=-1)  # (B, N, A)
                        replay_act_per_agent = torch.cat([act_cont, act_disc_oh], dim=-1)  # (B, N, A)
                    else:
                        pi_act_per_agent = pi_cont
                        replay_act_per_agent = act_cont

                    use_counterfactual = (
                        (not self.share_actor)
                        or (not self.share_critic)
                        or self.cfg.counterfactual_actor
                    )

                    if not use_counterfactual:
                        # Shared cooperative joint update (1 critic forward)
                        pi_joint = pi_act_per_agent.reshape(bsz, -1)
                        q1_pi = self.critic.q1_forward(torch.cat([state, pi_joint], dim=-1))
                        team_alive = alive.any(dim=-1).to(dtype=torch.float32)
                        if valid_sample is not None:
                            team_alive = team_alive * valid_sample.to(dtype=torch.float32)
                        actor_loss = -(q1_pi * team_alive).sum() / team_alive.sum().clamp_min(1.0)
                    else:
                        # Batched counterfactual replacement: (N, B, N, A) with ZERO Python loop
                        # Agent i uses pi_act_per_agent[:, i]; teammates j != i use replay actions.
                        eye = self._agent_mask_eye.view(self.num_agents, 1, self.num_agents, 1)
                        cf_acts = torch.where(
                            eye,
                            pi_act_per_agent.unsqueeze(0),
                            replay_act_per_agent.unsqueeze(0).detach(),
                        ).reshape(self.num_agents, bsz, -1)  # (N, B, N*A)
                        cf_state = state.unsqueeze(0).expand(self.num_agents, -1, -1)
                        cf_q_in = torch.cat([cf_state, cf_acts], dim=-1)  # (N, B, q_in)

                        if self.share_critic:
                            q1_cf = self.critic.q1_forward(
                                cf_q_in.reshape(self.num_agents * bsz, -1)
                            ).reshape(self.num_agents, bsz).transpose(0, 1)  # (B, N)
                        else:
                            q1_cf = self.critic.q1_forward(cf_q_in)  # (B, N)

                        m = alive.to(dtype=torch.float32)
                        if valid_sample is not None:
                            m = m * valid_sample.to(dtype=torch.float32).unsqueeze(-1)
                        per_agent_loss = -(q1_cf * m).sum(dim=0) / m.sum(dim=0).clamp_min(1.0)
                        actor_loss = per_agent_loss.mean()

                    liveness = valid_agent.to(torch.float32).unsqueeze(-1)
                    learned_axes = self._pre_tanh_learned_mask.view(1, 1, -1)
                    reg_mask = liveness * learned_axes

                    if float(self.cfg.pre_tanh_l2_weight) > 0.0:
                        # Crucially operate on RAW logits, not atanh(tanh(z)):
                        # the latter has zero gradient after FP32 tanh saturation.
                        tau_dz = float(self.cfg.pre_tanh_deadzone_tau)
                        if tau_dz > 0.0:
                            reg_sq = F.relu(pre_tanh_logits.abs() - tau_dz).square()
                        else:
                            reg_sq = pre_tanh_logits.square()
                        if self.share_actor:
                            pre_tanh_l2_penalty = (
                                (reg_sq * reg_mask).sum()
                                / reg_mask.sum().clamp_min(1.0)
                            )
                        else:
                            per_agent_reg = (
                                (reg_sq * reg_mask).sum(dim=(0, 2))
                                / reg_mask.sum(dim=(0, 2)).clamp_min(1.0)
                            )
                            pre_tanh_l2_penalty = per_agent_reg.mean()
                        actor_loss = actor_loss + float(self.cfg.pre_tanh_l2_weight) * pre_tanh_l2_penalty

                    with torch.no_grad():
                        actor_diagnostics_count = reg_mask.sum()
                        sat_denom = actor_diagnostics_count.clamp_min(1.0)
                        abs_z = pre_tanh_logits.detach().abs()
                        actor_sat95 = (
                            ((abs_z > 1.8317808).to(dtype=torch.float32) * reg_mask).sum()
                            / sat_denom
                        )
                        actor_sat99 = (
                            ((abs_z > 2.6466524).to(dtype=torch.float32) * reg_mask).sum()
                            / sat_denom
                        )
                        actor_tanh_grad_mean = (
                            ((1.0 - pi_cont_raw.detach().square()) * reg_mask).sum()
                            / sat_denom
                        )

                    self.actor_opt.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    _clip_grad_norm_batched_or_global(
                        self._actor_params,
                        self.cfg.grad_clip_norm,
                        per_agent_dim0=not self.share_actor,
                        num_agents=self.num_agents,
                    )
                    actor_valid = alive
                    if valid_sample is not None:
                        actor_valid = actor_valid & valid_sample.to(dtype=torch.bool).unsqueeze(-1)
                    actor_mask = (
                        actor_valid.any(dim=0) if not self.share_actor else actor_valid.any()
                    )
                    self.actor_opt.step(actor_mask)
                finally:
                    self.critic.requires_grad_(True)

                _foreach_polyak_update(
                    self._target_actor_params,
                    self._actor_params,
                    self.cfg.tau,
                    active=actor_mask,
                )

            _foreach_polyak_update(
                self._target_critic_params,
                self._critic_params,
                self.cfg.tau,
                active=self._pending_critic_mask,
            )
            self._pending_critic_mask.zero_()

        return {
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "pre_tanh_l2_penalty": pre_tanh_l2_penalty.detach(),
            "q1_mean": q1.detach().mean(),
            "q2_mean": q2.detach().mean(),
            "target_q_mean": y.detach().mean(),
            "actor_diagnostics_count": actor_diagnostics_count.detach(),
            "actor_diagnostics_measured": (actor_diagnostics_count > 0).detach(),
            "actor_component_tanh_grad_mean": actor_tanh_grad_mean.detach(),
            "actor_sat95": actor_sat95.detach(),
            "actor_sat99": actor_sat99.detach(),
            "actor_tanh_grad_mean": actor_tanh_grad_mean.detach(),
            "actor_cont_head_norm": self._actor_cont_head_norm().detach(),
        }

    def actor_state_dict_cpu(self) -> Dict[str, object]:
        """Lightweight CPU snapshot of actor (+ optional obs_norm) for async eval."""
        snap: Dict[str, object] = {
            "_actor_contract": actor_contract(self),
            "actor": {k: v.detach().to("cpu", copy=True) for k, v in self.actor.state_dict().items()},
        }
        if self.obs_norm is not None:
            snap["obs_norm"] = {
                k: v.detach().to("cpu", copy=True) for k, v in self.obs_norm.state_dict().items()
            }
        return snap

    def load_actor_state_dict(self, snapshot: Dict[str, object]) -> None:
        """Load lightweight actor (+ optional obs_norm) snapshot onto ``self.device``."""
        validate_actor_snapshot(self, snapshot)
        if "actor" in snapshot and isinstance(snapshot["actor"], dict):
            self.actor.load_state_dict(
                {k: v.to(device=self.device, non_blocking=True) for k, v in snapshot["actor"].items()},
                strict=True,
            )
            if self.obs_norm is not None and "obs_norm" in snapshot and isinstance(snapshot["obs_norm"], dict):
                self.obs_norm.load_state_dict(
                    {k: v.to(device=self.device, non_blocking=True) for k, v in snapshot["obs_norm"].items()},
                    strict=True,
                )
        else:
            self.actor.load_state_dict(
                {k: v.to(device=self.device, non_blocking=True) for k, v in snapshot.items()},
                strict=True,
            )

    def load_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ):
        sd = dict(state_dict)
        if (
            self.rew_norm is not None
            and "rew_norm.G_r" in sd
            and sd["rew_norm.G_r"].shape != self.rew_norm.G_r.shape
        ):
            self.rew_norm.G_r = torch.zeros_like(sd["rew_norm.G_r"], device=self.device)
            self.rew_norm.num_envs = int(sd["rew_norm.G_r"].shape[0])
        if "_pending_critic_mask" not in sd:
            sd["_pending_critic_mask"] = torch.zeros_like(self._pending_critic_mask)
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def save(self, path: Union[str, Path]) -> None:
        """Save model, optimizers, config, normalizers, and update counter."""
        ckpt = {
            "learner_class": type(self).__name__,
            "config": asdict(self.cfg),
            "model_state_dict": self.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "update_steps": self.update_steps,
        }
        torch.save(ckpt, str(path))

    def load(
        self, path: Union[str, Path], *, load_optimizers: bool = True
    ) -> Dict[str, object]:
        """Load checkpoint onto ``self.device``."""
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        validate_native_checkpoint(self, ckpt, load_optimizers=load_optimizers)
        self.load_state_dict(ckpt["model_state_dict"])
        if load_optimizers and "actor_opt" in ckpt and "critic_opt" in ckpt:
            self.actor_opt.load_state_dict(ckpt["actor_opt"])
            self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self.update_steps = int(ckpt.get("update_steps", 0))
        return ckpt
