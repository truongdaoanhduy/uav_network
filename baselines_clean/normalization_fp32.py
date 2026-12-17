"""Strict IEEE-754 FP32 zero-sync GPU normalizers for off-policy CTDE MARL.

Implements:
1. ``EmpiricalObsNormalizerFP32``:
   Parallel Welford/Chan running mean & variance on GPU with ``eps=1e-2`` and
   symmetric output clipping ``[-clip, clip]`` (default ``10.0``), following
   SimBa (ICLR 2025), SimbaV2 (ICML 2025), FastTD3 (arXiv:2505.22642), and
   FlashSAC (RSS 2026). Zero CPU-GPU host synchronizations.

2. ``ReturnScaledRewardNormalizerFP32``:
   Exact FastTD3 / FlashSAC return-scaled reward normalizer:
       transition_return = gamma * G_r + reward
       G_r = where(done, 0, transition_return)
       denom = max(sqrt(var(G_r) + eps), G_r_max / g_max)
   where ``done = terminated | truncated`` resets the per-environment discounted
   return accumulator (while the critic Bellman target masks ``terminated`` ONLY).
   Zero CPU-GPU host synchronizations, strict FP32.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


class EmpiricalObsNormalizerFP32(nn.Module):
    """GPU-resident Welford/Chan running observation normalizer in strict FP32.

    Stores ``mean``, ``var``, ``m2`` as FP32 buffers and exact ``count`` as int64
    so ``state_dict()`` and ``load_state_dict()`` serialize and restore all
    statistics seamlessly across checkpoints and async eval snapshots.

    Zero CPU-GPU host synchronizations inside ``update()`` and ``forward()``.
    """

    def __init__(
        self,
        obs_dim: int,
        *,
        eps: float = 1e-2,
        clip: float = 10.0,
        exclude_indices: Optional[Sequence[int]] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        super().__init__()
        if int(obs_dim) <= 0:
            raise ValueError(f"obs_dim must be positive, got {obs_dim}")
        self.obs_dim = int(obs_dim)
        self.eps = float(eps)
        self.clip = float(clip)

        dev = torch.device(device)
        self.register_buffer("mean", torch.zeros((self.obs_dim,), dtype=torch.float32, device=dev))
        self.register_buffer("var", torch.ones((self.obs_dim,), dtype=torch.float32, device=dev))
        self.register_buffer("m2", torch.zeros((self.obs_dim,), dtype=torch.float32, device=dev))
        self.register_buffer("count", torch.zeros((), dtype=torch.int64, device=dev))

        norm_mask = torch.ones((self.obs_dim,), dtype=torch.bool, device=dev)
        if exclude_indices is not None:
            for idx in exclude_indices:
                norm_mask[int(idx)] = False
        self.register_buffer("norm_mask", norm_mask)

    @torch.no_grad()
    def reset(self) -> None:
        """Reset running statistics to initial identity state."""
        self.mean.zero_()
        self.var.fill_(1.0)
        self.m2.zero_()
        self.count.zero_()

    @torch.no_grad()
    def update(
        self,
        obs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Update running mean and variance via parallel Chan merging (zero syncs).

        Args:
            obs: ``(..., obs_dim)`` FP32 tensor.
            mask: Optional ``(...,)`` boolean/float validity mask (e.g. alive agents).
        """
        if not self.training:return
        if obs.ndim<1 or obs.shape[-1]!=self.obs_dim:
            raise ValueError('Observation shape must end in obs_dim')
        x = obs.detach().to(device=self.mean.device, dtype=torch.float32).reshape(-1, self.obs_dim)
        if x.shape[0] == 0:
            return

        if mask is not None:
            if mask.numel()!=x.shape[0]:raise ValueError('Observation mask shape mismatch')
            # A positive validity mask selects a sample; it is not a fractional weight.
            valid = mask.detach().to(device=self.mean.device).reshape(-1, 1)>0
            batch_count = valid.sum(dtype=torch.int64)
            safe_bc = batch_count.to(torch.float32).clamp_min(1.0)
            batch_mean = torch.where(valid,x,0.).sum(dim=0) / safe_bc
            batch_m2 = torch.where(valid,(x - batch_mean).square(),0.).sum(dim=0)
            has_data = batch_count > 0
        else:
            batch_count = torch.tensor(x.shape[0], dtype=torch.int64, device=self.mean.device)
            batch_mean = x.mean(dim=0)
            batch_m2 = (x - batch_mean).square().sum(dim=0)
            has_data = torch.ones((), dtype=torch.bool, device=self.mean.device)

        tot_count = self.count + batch_count
        old_count = self.count.to(torch.float32)
        batch_count_f32 = batch_count.to(torch.float32)
        safe_tot = tot_count.to(torch.float32).clamp_min(1.0)

        delta = batch_mean - self.mean
        new_mean = self.mean + delta * (batch_count_f32 / safe_tot)
        new_m2 = self.m2 + batch_m2 + delta.square() * (old_count * (batch_count_f32 / safe_tot))
        new_var = (new_m2 / safe_tot).clamp_min(0.0)

        self.mean.copy_(torch.where(has_data, new_mean, self.mean))
        self.m2.copy_(torch.where(has_data, new_m2, self.m2))
        self.var.copy_(torch.where(has_data, new_var, self.var))
        self.count.copy_(torch.where(has_data, tot_count, self.count))

    def _effective_std(self) -> torch.Tensor:
        eff_var = torch.where(self.count > 1.0, self.var, torch.ones_like(self.var))
        return torch.sqrt(eff_var.clamp_min(0.0)) + self.eps

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        """Normalize observations without updating running statistics."""
        if obs.ndim<1 or obs.shape[-1]!=self.obs_dim:
            raise ValueError('Observation shape must end in obs_dim')
        x = obs.to(device=self.mean.device, dtype=torch.float32)
        std = self._effective_std()
        normed = (x - self.mean) / std
        if self.clip > 0.0:
            normed = normed.clamp(-self.clip, self.clip)
        return torch.where(self.norm_mask, normed, x)

    def unnormalize(self, obs_norm: torch.Tensor) -> torch.Tensor:
        """Invert normalization (up to clipping)."""
        x = obs_norm.to(device=self.mean.device, dtype=torch.float32)
        std = self._effective_std()
        raw = x * std + self.mean
        return torch.where(self.norm_mask, raw, x)

    def forward(
        self,
        obs: torch.Tensor,
        *,
        update: bool = False,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Optionally update running stats and return normalized FP32 observations."""
        if update:
            self.update(obs, mask=mask)
        return self.normalize(obs)


class ReturnScaledRewardNormalizerFP32(nn.Module):
    """Exact FastTD3 / FlashSAC return-scaled reward normalizer in strict FP32.

    Tracks per-environment discounted returns online on GPU:
        transition_return = gamma * G_r + reward
       G_r = where(done, 0, transition_return)
        G_r_max = max(G_r_max, max(|G_r|))
        denom = max(sqrt(var(G_r) + eps), G_r_max / g_max)
        r_scaled = reward / denom

    IMPORTANT:
    - ``done`` passed to ``update()`` MUST be ``terminated | truncated`` so episode
      boundaries reset the return accumulator cleanly.
    - The critic Bellman target MUST still mask bootstrapping on ``terminated`` ONLY.
    """

    def __init__(
        self,
        num_envs: int = 1024,
        *,
        gamma: float = 0.99,
        g_max: float = 10.0,
        eps: float = 1e-8,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        super().__init__()
        if int(num_envs) <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        if float(g_max) <= 0.0:
            raise ValueError(f"g_max must be positive, got {g_max}")

        self.num_envs = int(num_envs)
        self.gamma = float(gamma)
        self.g_max = float(g_max)
        self.eps = float(eps)

        dev = torch.device(device)
        self.register_buffer("G_r", torch.zeros((self.num_envs,), dtype=torch.float32, device=dev))
        self.register_buffer("G_r_max", torch.zeros((), dtype=torch.float32, device=dev))
        self.register_buffer("mean", torch.zeros((), dtype=torch.float32, device=dev))
        self.register_buffer("var", torch.ones((), dtype=torch.float32, device=dev))
        self.register_buffer("m2", torch.zeros((), dtype=torch.float32, device=dev))
        self.register_buffer("count", torch.zeros((), dtype=torch.int64, device=dev))

    @torch.no_grad()
    def reset(self) -> None:
        """Reset return accumulator and running statistics."""
        self.G_r.zero_()
        self.G_r_max.zero_()
        self.mean.zero_()
        self.var.fill_(1.0)
        self.m2.zero_()
        self.count.zero_()

    @torch.no_grad()
    def update(self, reward: torch.Tensor, done: torch.Tensor) -> None:
        """Update discounted return statistics on GPU with zero host syncs.

        Args:
            reward: ``(E,)`` or ``(E, N)`` FP32 step rewards.
            done: ``(E,)`` bool/uint8/float episode-reset mask (``terminated | truncated``).
        """
        if not self.training:return
        if (reward.ndim not in (1,2) or reward.shape[0]!=self.num_envs
                or tuple(done.shape)!=(self.num_envs,)):
            raise ValueError('Reward/done shape must match the fixed environment batch')
        dev = self.G_r.device
        r = reward.detach().to(device=dev, dtype=torch.float32)
        if r.ndim > 1:
            r = r.mean(dim=-1)
        d = done.detach().to(device=dev, dtype=torch.float32).reshape(-1)

        # Include terminal reward in the return-statistics sample; reset the
        # accumulator AFTER recording this transition, not before adding reward.
        # Otherwise the next episode inherits its predecessor's terminal reward.
        transition_return = self.gamma * self.G_r + r
        self.G_r.copy_(torch.where(d > 0.0, torch.zeros_like(transition_return), transition_return))

        batch_max = transition_return.abs().max()
        self.G_r_max.copy_(torch.maximum(self.G_r_max, batch_max))

        # Parallel Chan running mean & variance of G_r (zero host sync)
        batch_count = torch.tensor(transition_return.shape[0], dtype=torch.int64, device=dev)
        batch_mean = transition_return.mean()
        batch_m2 = (transition_return - batch_mean).square().sum()

        tot_count = self.count + batch_count
        old_count = self.count.to(torch.float32)
        batch_count_f32 = batch_count.to(torch.float32)
        safe_tot = tot_count.to(torch.float32).clamp_min(1.0)

        delta = batch_mean - self.mean
        new_mean = self.mean + delta * (batch_count_f32 / safe_tot)
        new_m2 = self.m2 + batch_m2 + delta.square() * (old_count * (batch_count_f32 / safe_tot))
        new_var = (new_m2 / safe_tot).clamp_min(0.0)

        self.mean.copy_(new_mean)
        self.m2.copy_(new_m2)
        self.var.copy_(new_var)
        self.count.copy_(tot_count)

    def get_scale(self) -> torch.Tensor:
        """Return current scalar FP32 denominator ``max(sqrt(var(G_r) + eps), G_r_max / g_max)``."""
        eff_var = torch.where(self.count > 1.0, self.var, torch.ones_like(self.var))
        std_term = torch.sqrt(eff_var.clamp_min(0.0) + self.eps)
        max_term = self.G_r_max / self.g_max
        return torch.maximum(std_term, max_term).clamp_min(self.eps)

    def scale(self, reward: torch.Tensor) -> torch.Tensor:
        """Scale rewards by the current return-dispersion denominator."""
        r = reward.to(device=self.G_r.device, dtype=torch.float32)
        return r / self.get_scale()

    def forward(self, reward: torch.Tensor) -> torch.Tensor:
        return self.scale(reward)
