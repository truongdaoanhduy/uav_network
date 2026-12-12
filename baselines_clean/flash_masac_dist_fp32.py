"""High-convergence strict IEEE-754 FP32 FlashMASAC + Distributional Critic learner.

Grounded in:
- FlashSAC (Kim/Lee et al., RSS 2026, arXiv:2604.04539): ``FlashSACEmbedder`` ->
  ``FlashSACBlock`` -> ``UnitRMSNorm`` -> post-step weight normalization ->
  batched twin distributional categorical critics, empirical obs normalization,
  return-scaled reward normalization, ``ZeroDriftMaskedAdamFP32``, ``torch._foreach_*`` EMA.
- BenchMARL MASAC (Bettini et al., JMLR 2024): CTDE shared or batched-independent
  stochastic actors & centralized twin critics, current-policy detached teammates
  in independent mode, ``BranchlessMaskedAdamFP32`` for ``log_alpha_c`` / ``log_alpha_d``.
- Distributional Critics: C51 categorical soft Bellman projection (Bellemare et al.,
  ICML 2017) with entropy-shifted support AND HL-Gauss Gaussian-smoothed categorical
  loss (Farebrother et al., ICML 2024, ``sigma / delta_z = 0.75``).
- Exact Unit-Disk Continuous Policy Geometry (``T3-LIMIT-07`` fix):
  ``xy_geometry="radial_disk"`` (default) applies the C^inf bijective radial-tanh
  diffeomorphism ``a_xy = tanh(||u||_2) * u / ||u||_2`` with exact FP32-safe
  closed-form ``log|det J(u)|`` (6th-order Taylor near ``u=0``, softplus sech^2
  for large ``r``), eliminating the 21.5% box-corner clipping bias with zero NaNs.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
from baselines_clean.checkpoint_contract_fp32 import (
    actor_contract, validate_actor_snapshot, validate_native_checkpoint,
)
import torch.nn as nn
import torch.nn.functional as F
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32
from baselines_clean.zero_drift_distributional_fp32 import (
    clip_grad_norm_twin_ensemble_,
    c51_categorical_projection_deterministic,
    normalize_active_hyperdense_weights_,
    polyak_active_distributional_,
)

try:
    from .fast_matd3_simbav2_fp32 import (
        HyperDense,
        Scaler,
        _BatchedHyperDense,
        _BatchedOutputLinear,
        _foreach_polyak_ema,
        l2normalize,
    )
    from .masac_benchmarl_fp32 import (
        LOG_STD_MAX,
        LOG_STD_MIN,
        BranchlessMaskedAdamFP32,
    )
    from .matd3_benchmarl_fp32 import (
        Neighbor82ActionAdapter,
        _clip_grad_norm_batched_or_global,
        masked_st_gumbel_softmax,
    )
    from .normalization_fp32 import (
        EmpiricalObsNormalizerFP32,
        ReturnScaledRewardNormalizerFP32,
    )
except ImportError:
    from fast_matd3_simbav2_fp32 import (
        HyperDense,
        Scaler,
        _BatchedHyperDense,
        _BatchedOutputLinear,
        _foreach_polyak_ema,
        l2normalize,
    )
    from masac_benchmarl_fp32 import (
        LOG_STD_MAX,
        LOG_STD_MIN,
        BranchlessMaskedAdamFP32,
    )
    from matd3_benchmarl_fp32 import (
        Neighbor82ActionAdapter,
        _clip_grad_norm_batched_or_global,
        masked_st_gumbel_softmax,
    )
    from normalization_fp32 import (
        EmpiricalObsNormalizerFP32,
        ReturnScaledRewardNormalizerFP32,
    )

_LOG_2: float = math.log(2.0)
_LOG_2PI: float = math.log(2.0 * math.pi)
_SQRT_2: float = math.sqrt(2.0)


def radial_tanh_xy(u_xy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact C^inf bijective 2D unit-disk map ``R^2 -> B_2(0, 1)`` and ``log|det J(u)|``.

    Uses:
    - 6th-order even-power Taylor polynomial in ``r^2`` for ``r^2 < 1e-4`` (zero
      ``sqrt(0)`` backward NaN, truncation error ``< 1e-16``).
    - Overflow/underflow-free identity ``log sech(r) = ln(2) - r - softplus(-2r)``
      for ``r^2 >= 1e-4`` (finite and exact even at ``r = 50+`` in strict FP32).

    Args:
        u_xy: ``(..., 2)`` pre-squash Gaussian sample in FP32.

    Returns:
        ``(a_xy, log_det)`` where ``a_xy`` has shape ``(..., 2)`` with ``||a_xy||_2 < 1``
        and ``log_det`` has shape ``(...,)``.
    """
    r2 = (u_xy * u_xy).sum(dim=-1)
    # Clamp BEFORE sqrt so unselected branch never evaluates 1/(2*sqrt(0)) = inf -> NaN
    r_safe = torch.sqrt(torch.clamp(r2, min=1e-8))
    small = r2 < 1e-4

    r4 = r2 * r2
    r6 = r4 * r2

    scale_taylor = 1.0 - (1.0 / 3.0) * r2 + (2.0 / 15.0) * r4 - (17.0 / 315.0) * r6
    scale = torch.where(small, scale_taylor, torch.tanh(r_safe) / r_safe)
    a_xy = u_xy * scale.unsqueeze(-1)

    log_sech = _LOG_2 - r_safe - F.softplus(-2.0 * r_safe)
    log_det_large = torch.log(torch.tanh(r_safe).clamp_min(1e-38)) - torch.log(r_safe) + 2.0 * log_sech
    log_det_taylor = -(4.0 / 3.0) * r2 + (11.0 / 45.0) * r4 - (188.0 / 2835.0) * r6
    log_det = torch.where(small, log_det_taylor, log_det_large)
    return a_xy, log_det


class UnitRMSNorm(nn.Module):
    """Parameter-free unit RMS normalization along the last dimension (strict FP32)."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)


class FlashSACEmbedder(nn.Module):
    """FlashSAC embedder: append ``c_shift`` -> L2 -> HyperDense -> Scaler -> UnitRMSNorm."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        *,
        c_shift: float = 3.0,
        num_nets: int = 0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.c_shift = float(c_shift)
        self.num_nets = int(num_nets)

        if self.num_nets > 0:
            self.dense: nn.Module = _BatchedHyperDense(self.num_nets, self.in_dim + 1, self.hidden_dim)
        else:
            self.dense = HyperDense(self.in_dim + 1, self.hidden_dim)
        self.scaler = Scaler(
            self.hidden_dim,
            init=math.sqrt(2.0 / self.hidden_dim),
            scale=1.0 / math.sqrt(self.hidden_dim),
            num_nets=self.num_nets,
        )
        self.norm = UnitRMSNorm()

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.dense.normalize_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shift = torch.full((*x.shape[:-1], 1), self.c_shift, dtype=x.dtype, device=x.device)
        x = l2normalize(torch.cat([x, shift], dim=-1))
        x = self.dense(x)
        x = self.scaler(x)
        return self.norm(x)


class FlashSACBlock(nn.Module):
    """FlashSAC inverted residual block with UnitRMSNorm and hyperspherical LERP."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        expansion: int = 4,
        scaler_init: float = 0.5,
        num_nets: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.expansion = int(expansion)
        self.num_nets = int(num_nets)
        inner_dim = self.hidden_dim * self.expansion

        if self.num_nets > 0:
            self.fc1: nn.Module = _BatchedHyperDense(self.num_nets, self.hidden_dim, inner_dim)
            self.fc2: nn.Module = _BatchedHyperDense(self.num_nets, inner_dim, self.hidden_dim)
        else:
            self.fc1 = HyperDense(self.hidden_dim, inner_dim)
            self.fc2 = HyperDense(inner_dim, self.hidden_dim)

        self.pre_norm = UnitRMSNorm()
        self.mid_norm = UnitRMSNorm()
        self.out_norm = UnitRMSNorm()
        self.alpha_scaler = Scaler(
            self.hidden_dim,
            init=float(scaler_init),
            scale=1.0 / math.sqrt(self.hidden_dim),
            num_nets=self.num_nets,
        )

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.fc1.normalize_parameters()
        self.fc2.normalize_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = F.silu(self.fc1(self.pre_norm(x)))
        h = self.mid_norm(self.fc2(h))
        return self.out_norm(residual + self.alpha_scaler(h - residual))


class FlashSACActor(nn.Module):
    """FlashSAC stochastic hybrid actor (shared or batched-independent)."""

    def __init__(
        self,
        *,
        num_agents: int,
        obs_dim: int,
        cont_dim: int,
        disc_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 1,
        expansion: int = 4,
        c_shift: float = 3.0,
        share_actor: bool = True,
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.cont_dim = int(cont_dim)
        self.disc_dim = int(disc_dim)
        self.share_actor = bool(share_actor)
        out_dim = 2 * self.cont_dim + self.disc_dim
        num_nets = 0 if self.share_actor else self.num_agents
        in_dim = self.obs_dim + self.num_agents if self.share_actor else self.obs_dim

        self.embedder = FlashSACEmbedder(in_dim, hidden_dim, c_shift=c_shift, num_nets=num_nets)
        scaler_init = 1.0 / float(max(1, num_blocks + 1))
        self.blocks = nn.ModuleList(
            [
                FlashSACBlock(
                    hidden_dim,
                    expansion=expansion,
                    scaler_init=scaler_init,
                    num_nets=num_nets,
                )
                for _ in range(int(num_blocks))
            ]
        )
        self.final_norm = UnitRMSNorm()
        if self.share_actor:
            self.head: nn.Module = nn.Linear(hidden_dim, out_dim)
            self.register_buffer("_agent_eye", torch.eye(self.num_agents, dtype=torch.float32))
        else:
            self.head = _BatchedOutputLinear(self.num_agents, hidden_dim, out_dim)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.embedder.normalize_parameters()
        for blk in self.blocks:
            blk.normalize_parameters()

    def forward(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        bsz, n_ag, _ = obs.shape
        if self.share_actor:
            ids = self._agent_eye.unsqueeze(0).expand(bsz, -1, -1)
            x = torch.cat([obs, ids], dim=-1).reshape(bsz * n_ag, -1)
            h = self.embedder(x)
            for blk in self.blocks:
                h = blk(h)
            raw = self.head(self.final_norm(h)).reshape(bsz, n_ag, -1)
        else:
            x = obs.transpose(0, 1).contiguous()
            h = self.embedder(x)
            for blk in self.blocks:
                h = blk(h)
            raw = self.head(self.final_norm(h)).transpose(0, 1)

        mean = raw[..., : self.cont_dim]
        log_std = raw[..., self.cont_dim : 2 * self.cont_dim].clamp(LOG_STD_MIN, LOG_STD_MAX)
        disc_logits = raw[..., 2 * self.cont_dim :] if self.disc_dim > 0 else None
        return mean, log_std, disc_logits


class EnsembleFlashSACCritic(nn.Module):
    """Batched twin distributional categorical centralized critic ``(2, B, M)`` or ``(2, B, N, M)``."""

    def __init__(
        self,
        *,
        num_agents: int,
        q_in_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        expansion: int = 4,
        c_shift: float = 3.0,
        num_atoms: int = 101,
        v_min: float = -10.0,
        v_max: float = 10.0,
        share_critic: bool = True,
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.q_in_dim = int(q_in_dim)
        self.num_atoms = int(num_atoms)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.share_critic = bool(share_critic)

        # Single batched bmm across both twin critics (2 when shared, 2*N when independent)
        self.num_ensemble = 2 if self.share_critic else (2 * self.num_agents)
        self.embedder = FlashSACEmbedder(
            q_in_dim, hidden_dim, c_shift=c_shift, num_nets=self.num_ensemble
        )
        scaler_init = 1.0 / float(max(1, num_blocks + 1))
        self.blocks = nn.ModuleList(
            [
                FlashSACBlock(
                    hidden_dim,
                    expansion=expansion,
                    scaler_init=scaler_init,
                    num_nets=self.num_ensemble,
                )
                for _ in range(int(num_blocks))
            ]
        )
        self.final_norm = UnitRMSNorm()
        self.head = _BatchedOutputLinear(self.num_ensemble, hidden_dim, self.num_atoms)

        self.register_buffer(
            "support",
            torch.linspace(self.v_min, self.v_max, self.num_atoms, dtype=torch.float32),
        )
        # Bin edges for HL-Gauss (num_atoms + 1 edges spanning [v_min - dz/2, v_max + dz/2])
        dz = (self.v_max - self.v_min) / float(self.num_atoms - 1)
        edges = torch.linspace(
            self.v_min - 0.5 * dz, self.v_max + 0.5 * dz, self.num_atoms + 1, dtype=torch.float32
        )
        self.register_buffer("bin_edges", edges)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.embedder.normalize_parameters()
        for blk in self.blocks:
            blk.normalize_parameters()

    def forward(self, q_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate twin critics in a single batched pass.

        Returns:
            ``(logits1, logits2)`` with shape ``(B, M)`` if ``share_critic=True``,
            else ``(B, N, M)``.
        """
        if self.share_critic:
            # (B, D) -> (2, B, D)
            x = q_in.unsqueeze(0).expand(2, -1, -1).contiguous()
            h = self.embedder(x)
            for blk in self.blocks:
                h = blk(h)
            out = self.head(self.final_norm(h))  # (2, B, M)
            return out[0], out[1]

        if q_in.ndim == 2:
            # (B, D) -> (2*N, B, D)
            bsz = q_in.shape[0]
            x = q_in.unsqueeze(0).expand(self.num_ensemble, -1, -1).contiguous()
        else:
            # (N, B, D) -> (2*N, B, D)
            bsz = q_in.shape[1]
            x = torch.cat([q_in, q_in], dim=0).contiguous()

        h = self.embedder(x)
        for blk in self.blocks:
            h = blk(h)
        out = self.head(self.final_norm(h))  # (2*N, B, M)
        out = out.view(2, self.num_agents, bsz, self.num_atoms).transpose(1, 2)  # (2, B, N, M)
        return out[0], out[1]

    def expected_q(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return (probs * self.support).sum(dim=-1)


def c51_soft_bellman_projection(
    target_probs: torch.Tensor,
    rewards: torch.Tensor,
    not_terminated: torch.Tensor,
    entropy_term: torch.Tensor,
    support: torch.Tensor,
    *,
    gamma: float,
    v_min: float,
    v_max: float,
) -> torch.Tensor:
    """Exact strict-FP32 C51 soft Bellman projection with entropy bonus.

    Shifts support by ``r + gamma * (1 - term) * (z_j - ent_term)`` clamped to ``[v_min, v_max]``.
    """
    num_atoms = support.shape[0]
    delta_z = (float(v_max) - float(v_min)) / float(num_atoms - 1)

    batch_shape = target_probs.shape[:-1]
    flat_probs = target_probs.reshape(-1, num_atoms)
    flat_rew = torch.broadcast_to(rewards, batch_shape).reshape(-1, 1)
    flat_not_term = torch.broadcast_to(not_terminated, batch_shape).reshape(-1, 1)
    flat_ent = torch.broadcast_to(entropy_term, batch_shape).reshape(-1, 1)

    tz = (flat_rew + float(gamma) * flat_not_term * (support.unsqueeze(0) - flat_ent)).clamp(
        float(v_min), float(v_max)
    )
    b = (tz - float(v_min)) / delta_z
    l = b.floor().to(dtype=torch.int64).clamp(0, num_atoms - 1)
    u = b.ceil().to(dtype=torch.int64).clamp(0, num_atoms - 1)

    u_weight = b - l.to(dtype=torch.float32)
    l_weight = 1.0 - u_weight

    proj = torch.zeros_like(flat_probs)
    proj.scatter_add_(dim=-1, index=l, src=flat_probs * l_weight)
    proj.scatter_add_(dim=-1, index=u, src=flat_probs * u_weight)
    return proj.reshape_as(target_probs)


def hl_gauss_target_probs(
    scalar_target: torch.Tensor,
    bin_edges: torch.Tensor,
    *,
    sigma_ratio: float = 0.75,
    v_min: float = -10.0,
    v_max: float = 10.0,
) -> torch.Tensor:
    """Exact HL-Gauss (Farebrother et al., ICML 2024) Gaussian bin-smoothed target."""
    num_atoms = bin_edges.shape[0] - 1
    delta_z = (float(v_max) - float(v_min)) / float(num_atoms - 1)
    sigma = float(sigma_ratio) * delta_z
    denom = _SQRT_2 * sigma

    y = scalar_target.clamp(float(v_min), float(v_max)).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((bin_edges - y) / denom))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


@dataclass
class FlashMASACDistConfig:
    """Configuration for ``FlashMASACDistFP32``."""

    num_agents: int = 6
    obs_dim: int = 90
    cont_dim: int = 4
    disc_dim: int = 8
    privileged_dim: int = 0
    num_envs: int = 1024
    actor_hidden_dim: int = 256
    critic_hidden_dim: int = 256
    actor_num_blocks: int = 1
    critic_num_blocks: int = 2
    expansion: int = 4
    c_shift: float = 3.0
    num_atoms: int = 101
    v_min: float = -10.0
    v_max: float = 10.0
    dist_loss: str = "c51"  # "c51" or "hl_gauss"
    hl_gauss_sigma_ratio: float = 0.75
    xy_geometry: str = "radial_disk"  # "radial_disk" (exact bijection) or "box"
    share_param: bool = True
    share_actor: Optional[bool] = None
    share_critic: Optional[bool] = None
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    init_alpha_c: float = 0.2
    init_alpha_d: float = 0.2
    log_alpha_min: float = -10.0
    log_alpha_max: float = 2.0
    target_entropy_c: Optional[float] = None
    disc_entropy_ratio: float = 0.5
    auto_alpha: bool = True
    gumbel_tau: float = 1.0
    obs_norm_eps: float = 1e-2
    obs_norm_clip: float = 10.0
    use_obs_norm: bool = True
    use_reward_norm: bool = True
    reward_norm_g_max: float = 10.0
    reward_norm_eps: float = 1e-8
    grad_clip_norm: float = 10.0
    motion_dim: int = 2
    alive_obs_idx: Optional[int] = 9
    power_cap_w: float = 0.5
    p_min_w: float = 0.025
    p_max_w: float = 0.5
    silent_idx: int = 0
    fixed_rf_power_w: Optional[Tuple[Optional[float], ...]] = None
    # V399 determinism & warmup parity (vanilla defaults preserve V398)
    deterministic_c51: bool = False
    critic_warmup_updates: int = 0


class FlashMASACDistFP32(nn.Module):
    """High-convergence strict-FP32 FlashMASAC + Distributional Critic + Radial-Tanh learner."""

    def __init__(
        self,
        config: Optional[FlashMASACDistConfig] = None,
        *,
        device: Union[str, torch.device] = "cuda",
        **kwargs,
    ) -> None:
        super().__init__()
        if config is None:
            config = FlashMASACDistConfig(**kwargs)
        elif kwargs:
            merged = asdict(config)
            merged.update(kwargs)
            config = FlashMASACDistConfig(**merged)

        if config.xy_geometry not in ("radial_disk", "box"):
            raise ValueError(f"xy_geometry must be 'radial_disk' or 'box', got {config.xy_geometry!r}")
        if config.dist_loss not in ("c51", "hl_gauss"):
            raise ValueError(f"dist_loss must be 'c51' or 'hl_gauss', got {config.dist_loss!r}")
        if int(config.critic_warmup_updates) < 0:
            raise ValueError("critic_warmup_updates must be >= 0")

        self.cfg = config
        self.device = torch.device(device)
        self.num_agents = int(config.num_agents)
        self.obs_dim = int(config.obs_dim)
        self.cont_dim = int(config.cont_dim)
        self.disc_dim = int(config.disc_dim)
        self.privileged_dim = int(config.privileged_dim)
        self.share_actor = (
            bool(config.share_param) if config.share_actor is None else bool(config.share_actor)
        )
        self.share_critic = (
            bool(config.share_param) if config.share_critic is None else bool(config.share_critic)
        )

        # project_xy=False because radial_tanh_xy ALREADY maps R^2 -> B_2(0, 1) bijectively
        self.adapter = Neighbor82ActionAdapter(
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            motion_dim=config.motion_dim,
            alive_obs_idx=config.alive_obs_idx,
            project_xy=False,
            power_cap_w=config.power_cap_w,
            p_min_w=config.p_min_w,
            p_max_w=config.p_max_w,
            silent_idx=config.silent_idx,
            fixed_rf_power_w=config.fixed_rf_power_w,
        )

        self.act_dim_per_agent = self.cont_dim + self.disc_dim
        self.state_dim = self.num_agents * self.obs_dim + self.privileged_dim
        self.q_in_dim = self.state_dim + self.num_agents * self.act_dim_per_agent
        self.target_entropy_c = (
            -float(sum(self.adapter.learned_cont_mask))
            if config.target_entropy_c is None
            else float(config.target_entropy_c)
        )

        self.register_buffer(
            "_learned_cont_mask",
            torch.tensor(self.adapter.learned_cont_mask, dtype=torch.float32),
            persistent=False,
        )

        self.obs_norm = EmpiricalObsNormalizerFP32(
            self.obs_dim,
            eps=config.obs_norm_eps,
            clip=config.obs_norm_clip,
            device=self.device,
        )
        self.rew_norm = ReturnScaledRewardNormalizerFP32(
            num_envs=config.num_envs,
            gamma=config.gamma,
            g_max=config.reward_norm_g_max,
            eps=config.reward_norm_eps,
            device=self.device,
        )

        self.actor = FlashSACActor(
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            hidden_dim=config.actor_hidden_dim,
            num_blocks=config.actor_num_blocks,
            expansion=config.expansion,
            c_shift=config.c_shift,
            share_actor=self.share_actor,
        )
        self.critic = EnsembleFlashSACCritic(
            num_agents=self.num_agents,
            q_in_dim=self.q_in_dim,
            hidden_dim=config.critic_hidden_dim,
            num_blocks=config.critic_num_blocks,
            expansion=config.expansion,
            c_shift=config.c_shift,
            num_atoms=config.num_atoms,
            v_min=config.v_min,
            v_max=config.v_max,
            share_critic=self.share_critic,
        )
        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)

        # Temperature parameters + BranchlessMaskedAdamFP32 (zero syncs, zero drift on valid_count==1)
        alpha_shape = (1,) if self.share_actor else (self.num_agents,)
        init_log_ac = math.log(max(float(config.init_alpha_c), 1e-6))
        self.register_buffer(
            "log_alpha_c",
            torch.full(alpha_shape, init_log_ac, dtype=torch.float32),
        )
        self.alpha_c_opt = BranchlessMaskedAdamFP32(
            alpha_shape,
            lr=config.alpha_lr,
            min_val=config.log_alpha_min,
            max_val=config.log_alpha_max,
            device=self.device,
        )

        if self.disc_dim > 0:
            init_log_ad = math.log(max(float(config.init_alpha_d), 1e-6))
            self.register_buffer(
                "log_alpha_d",
                torch.full(alpha_shape, init_log_ad, dtype=torch.float32),
            )
            self.alpha_d_opt = BranchlessMaskedAdamFP32(
                alpha_shape,
                lr=config.alpha_lr,
                min_val=config.log_alpha_min,
                max_val=config.log_alpha_max,
                device=self.device,
            )
        else:
            self.register_buffer("log_alpha_d", None)
            self.alpha_d_opt = None

        self.register_buffer("_agent_mask_eye", torch.eye(self.num_agents, dtype=torch.bool))
        self.to(device=self.device, dtype=torch.float32)

        # Track2 guarded optimizer: zero momentum/step/parameter drift for
        # inactive agents, and all-invalid replay. Unfused: benchmark on T4.
        self.actor_opt = ZeroDriftMaskedAdamFP32(
            self.actor.parameters(), lr=float(config.actor_lr),
            num_agents=0 if self.share_actor else self.num_agents,
        )
        self.critic_opt = ZeroDriftMaskedAdamFP32(
            self.critic.parameters(), lr=float(config.critic_lr),
            num_agents=2 if self.share_critic else 2 * self.num_agents,
        )

        self._actor_params = tuple(self.actor.parameters())
        self._critic_params = tuple(self.critic.parameters())
        self._target_critic_params = tuple(self.target_critic.parameters())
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
        obs_f32 = obs.to(device=self.device, dtype=torch.float32)
        if self.cfg.use_obs_norm:
            alive = self.adapter.get_alive_mask(obs_f32, alive_mask)
            self.obs_norm.update(obs_f32, mask=alive)
        if self.cfg.use_reward_norm:
            self.rew_norm.update(reward, done)

    def _norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if self.cfg.use_obs_norm:
            return self.obs_norm.normalize(obs)
        return obs

    def _build_state(
        self, obs_norm: torch.Tensor, privileged: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        flat_obs = obs_norm.reshape(obs_norm.shape[0], -1)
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

    def _sample_policy(
        self,
        obs_raw: torch.Tensor,
        obs_norm: torch.Tensor,
        alive: torch.Tensor,
        *,
        valid_disc_mask: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_pre_tanh: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Single actor forward pass with exact radial-tanh unit-disk or box log-density."""
        mean, log_std, disc_logits = self.actor(obs_norm)
        std = torch.exp(log_std)
        u = mean if deterministic else (mean + std * torch.randn_like(mean))

        # Per-coordinate Gaussian log-prob
        log_prob_u = -0.5 * (((u - mean) / std).square() + 2.0 * log_std + _LOG_2PI)

        if self.cfg.xy_geometry == "radial_disk" and self.adapter.motion_dim >= 2 and self.cont_dim >= 2:
            a_xy, log_det_xy = radial_tanh_xy(u[..., :2])
            log_pi_xy = log_prob_u[..., :2].sum(dim=-1) - log_det_xy
            if self.cont_dim > 2:
                u_rest = u[..., 2:]
                a_rest = torch.tanh(u_rest)
                log_det_rest = 2.0 * (_LOG_2 - u_rest - F.softplus(-2.0 * u_rest))
                rest_mask = self._learned_cont_mask[2:]
                log_pi_rest = ((log_prob_u[..., 2:] - log_det_rest) * rest_mask).sum(dim=-1)
                raw_cont = torch.cat([a_xy, a_rest], dim=-1)
                log_pi_c = log_pi_xy + log_pi_rest
            else:
                raw_cont = a_xy
                log_pi_c = log_pi_xy
        else:
            raw_cont = torch.tanh(u)
            log_det = 2.0 * (_LOG_2 - u - F.softplus(-2.0 * u))
            log_pi_c = ((log_prob_u - log_det) * self._learned_cont_mask).sum(dim=-1)

        log_pi_c = torch.where(alive, log_pi_c, torch.zeros_like(log_pi_c))
        act_cont = self.adapter.apply_continuous(raw_cont, alive)

        if self.disc_dim == 0:
            if return_pre_tanh:
                return act_cont, log_pi_c, None, None, None, None, u
            return act_cont, log_pi_c, None, None, None, None

        assert disc_logits is not None
        valid_disc = self.adapter.get_valid_disc_mask(obs_raw, alive, valid_disc_mask)
        masked_logits = disc_logits.masked_fill(~valid_disc, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        probs = log_probs.exp().masked_fill(~valid_disc, 0.0)

        log_pi_d = torch.where(valid_disc, probs * log_probs, torch.zeros_like(probs)).sum(dim=-1)
        log_pi_d = torch.where(alive, log_pi_d, torch.zeros_like(log_pi_d))

        disc_oh, disc_idx = masked_st_gumbel_softmax(
            disc_logits,
            valid_disc,
            tau=self.cfg.gumbel_tau,
            add_gumbel_noise=not deterministic,
        )
        disc_oh, disc_idx = self.adapter.apply_discrete_dead_mask(disc_oh, disc_idx, alive)
        if return_pre_tanh:
            return act_cont, log_pi_c, disc_oh, disc_idx, log_pi_d, valid_disc, u
        return act_cont, log_pi_c, disc_oh, disc_idx, log_pi_d, valid_disc

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        *,
        explore: bool = True,
        alive_mask: Optional[torch.Tensor] = None,
        valid_disc_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Select actions for ``(B, N, obs_dim)`` with zero CPU-GPU syncs."""
        obs_raw = obs.to(device=self.device, dtype=torch.float32)
        alive = self.adapter.get_alive_mask(obs_raw, alive_mask)
        obs_norm = self._norm_obs(obs_raw)
        act_cont, _, _, disc_idx, _, _ = self._sample_policy(
            obs_raw,
            obs_norm,
            alive,
            valid_disc_mask=valid_disc_mask,
            deterministic=not explore,
        )
        if disc_idx is None:
            return act_cont, None
        return act_cont, disc_idx.to(dtype=torch.uint8)

    def _alpha_c_broadcast(self) -> torch.Tensor:
        return torch.exp(self.log_alpha_c).view(1, -1)

    def _alpha_d_broadcast(self) -> torch.Tensor:
        assert self.log_alpha_d is not None
        return torch.exp(self.log_alpha_d).view(1, -1)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Perform one strict-FP32, zero-sync FlashMASAC distributional update step."""
        obs_raw = batch["obs"].to(device=self.device, dtype=torch.float32)
        next_obs_raw = batch["next_obs"].to(device=self.device, dtype=torch.float32)
        act_cont = batch["act_cont"].to(device=self.device, dtype=torch.float32)
        reward_raw = batch["reward"].to(device=self.device, dtype=torch.float32)
        terminated = batch["terminated"].to(device=self.device, dtype=torch.float32)
        valid_sample = batch.get("valid_mask", None)
        if valid_sample is not None:
            valid_sample = valid_sample.to(device=self.device)
        priv = batch.get("privileged", None)
        next_priv = batch.get("next_privileged", None)

        bsz = obs_raw.shape[0]
        alive = self.adapter.get_alive_mask(obs_raw, batch.get("alive_mask", None))
        next_alive = self.adapter.get_alive_mask(next_obs_raw, batch.get("next_alive_mask", None))
        valid_agent = alive & (valid_sample.to(torch.bool).unsqueeze(-1)
                               if valid_sample is not None else torch.ones_like(alive))
        live_world = valid_agent.any(dim=-1)
        actor_active = (live_world.any() if self.share_actor else valid_agent.any(dim=0))
        critic_active_base = (live_world.any() if self.share_critic else valid_agent.any(dim=0))
        # Flash twin critic is a single K=2 or K=2*N vectorized ensemble.
        critic_active = critic_active_base.repeat(2)


        obs = self._norm_obs(obs_raw)
        next_obs = self._norm_obs(next_obs_raw)
        reward = self.rew_norm.scale(reward_raw) if self.cfg.use_reward_norm else reward_raw

        if self.disc_dim > 0:
            act_disc_idx = batch["act_disc"].to(device=self.device, dtype=torch.int64)
            act_disc_oh = F.one_hot(act_disc_idx, self.disc_dim).to(dtype=torch.float32)
        else:
            act_disc_oh = None

        state = self._build_state(obs, priv)
        next_state = self._build_state(next_obs, next_priv)
        replay_joint_act = self._pack_joint_action(act_cont, act_disc_oh)

        alpha_c = self._alpha_c_broadcast()
        alpha_d = self._alpha_d_broadcast() if self.disc_dim > 0 else None

        # ---- 1. Distributional Soft-Bellman Critic Update ----
        with torch.no_grad():
            next_cont, next_log_pi_c, next_oh, _, next_log_pi_d, _ = self._sample_policy(
                next_obs_raw,
                next_obs,
                next_alive,
                valid_disc_mask=batch.get("next_valid_disc_mask", None),
                deterministic=False,
            )
            next_joint_act = self._pack_joint_action(next_cont, next_oh)
            next_q_in = torch.cat([next_state, next_joint_act], dim=-1)
            t_logits1, t_logits2 = self.target_critic(next_q_in)
            t_probs1 = F.softmax(t_logits1, dim=-1)
            t_probs2 = F.softmax(t_logits2, dim=-1)
            tq1 = (t_probs1 * self.target_critic.support).sum(dim=-1)
            tq2 = (t_probs2 * self.target_critic.support).sum(dim=-1)

            # Joint team entropy sum over alive agents
            next_ent_term = alpha_c * next_log_pi_c
            if self.disc_dim > 0:
                assert alpha_d is not None and next_log_pi_d is not None
                next_ent_term = next_ent_term + alpha_d * next_log_pi_d
            team_next_ent = next_ent_term.sum(dim=-1)

            not_term = 1.0 - terminated
            if not self.share_critic:
                rew_t = reward.unsqueeze(-1) if reward.ndim == 1 else reward
                not_term_t = not_term.unsqueeze(-1)
                ent_t = team_next_ent.unsqueeze(-1)
            else:
                rew_t = reward.mean(dim=-1) if reward.ndim == 2 else reward
                not_term_t = not_term
                ent_t = team_next_ent

            min_tq = torch.minimum(tq1, tq2)
            target_q_scalar = rew_t + float(self.cfg.gamma) * not_term_t * (min_tq - ent_t)

            if self.cfg.dist_loss == "c51":
                use_q1 = (tq1 <= tq2).unsqueeze(-1)
                min_next_probs = torch.where(use_q1, t_probs1, t_probs2)
                if self.cfg.deterministic_c51 or torch.are_deterministic_algorithms_enabled():
                    target_dist = c51_categorical_projection_deterministic(
                        min_next_probs,
                        rew_t,
                        not_term_t,
                        self.cfg.gamma,
                        self.target_critic.support,
                        self.cfg.v_min,
                        self.cfg.v_max,
                        entropy_term=ent_t,
                    )
                else:
                    target_dist = c51_soft_bellman_projection(
                        min_next_probs,
                        rew_t,
                        not_term_t,
                        ent_t,
                        self.target_critic.support,
                        gamma=self.cfg.gamma,
                        v_min=self.cfg.v_min,
                        v_max=self.cfg.v_max,
                    )
            else:
                target_dist = hl_gauss_target_probs(
                    target_q_scalar,
                    self.target_critic.bin_edges,
                    sigma_ratio=self.cfg.hl_gauss_sigma_ratio,
                    v_min=self.cfg.v_min,
                    v_max=self.cfg.v_max,
                )

        q_in = torch.cat([state, replay_joint_act], dim=-1)
        logits1, logits2 = self.critic(q_in)
        ce1 = -(target_dist * F.log_softmax(logits1, dim=-1)).sum(dim=-1)
        ce2 = -(target_dist * F.log_softmax(logits2, dim=-1)).sum(dim=-1)

        w = (live_world if self.share_critic else valid_agent).to(dtype=torch.float32)
        if self.share_critic:
            critic_loss = ((w * ce1).sum() + (w * ce2).sum()) / w.sum().clamp_min(1.0)
        else:
            denom_per_agent = w.sum(dim=0).clamp_min(1.0)
            critic_loss = (((w * ce1).sum(dim=0) + (w * ce2).sum(dim=0)) / denom_per_agent).sum()

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        if self.share_critic:
            _clip_grad_norm_batched_or_global(
                self._critic_params,
                self.cfg.grad_clip_norm,
                per_agent_dim0=False,
                num_agents=self.num_agents,
            )
        else:
            clip_grad_norm_twin_ensemble_(
                self._critic_params, self.cfg.grad_clip_norm, self.num_agents
            )
        self.critic_opt.step(critic_active)
        normalize_active_hyperdense_weights_(self.critic, critic_active)

        actor_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_diagnostics_count = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_sat95 = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_sat99 = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_tanh_grad_mean = torch.zeros((), dtype=torch.float32, device=self.device)
        ent_c_mean = torch.zeros((), dtype=torch.float32, device=self.device)
        ent_d_mean = torch.zeros((), dtype=torch.float32, device=self.device)
        alpha_d_mean = (
            torch.exp(self.log_alpha_d).detach().mean()
            if (self.disc_dim > 0 and self.log_alpha_d is not None)
            else torch.zeros((), dtype=torch.float32, device=self.device)
        )

        # ---- 2. Actor & Temperature Updates (gated by critic_warmup_updates) ----
        if self.update_steps >= int(self.cfg.critic_warmup_updates):
            self.critic.requires_grad_(False)
            try:
                pi_cont, log_pi_c, pi_oh, _, log_pi_d, valid_disc, pi_pre_tanh = self._sample_policy(
                    obs_raw,
                    obs,
                    alive,
                    valid_disc_mask=batch.get("valid_disc_mask", None),
                    deterministic=False,
                    return_pre_tanh=True,
                )
                with torch.no_grad():
                    abs_u = pi_pre_tanh.detach().abs()
                    m_sat = (valid_agent.to(dtype=torch.float32).unsqueeze(-1)
                             * self._learned_cont_mask.view(1, 1, -1))
                    actor_diagnostics_count = m_sat.sum()
                    denom_sat = actor_diagnostics_count.clamp_min(1.0)
                    actor_sat95 = ((abs_u > 1.8317808).to(dtype=torch.float32) * m_sat).sum() / denom_sat
                    actor_sat99 = ((abs_u > 2.6466524).to(dtype=torch.float32) * m_sat).sum() / denom_sat
                    actor_tanh_grad_mean = ((1.0 - torch.tanh(abs_u).square()) * m_sat).sum() / denom_sat

                per_agent_ent = alpha_c * log_pi_c
                if self.disc_dim > 0:
                    assert alpha_d is not None and log_pi_d is not None
                    per_agent_ent = per_agent_ent + alpha_d * log_pi_d

                if self.share_actor and self.share_critic:
                    pi_joint = self._pack_joint_action(pi_cont, pi_oh)
                    l1_pi, l2_pi = self.critic(torch.cat([state, pi_joint], dim=-1))
                    q_pi = torch.minimum(self.critic.expected_q(l1_pi), self.critic.expected_q(l2_pi))
                    team_alive = alive.any(dim=-1).to(dtype=torch.float32)
                    if valid_sample is not None:
                        team_alive = team_alive * valid_sample.to(dtype=torch.float32)
                    actor_loss = (
                        (per_agent_ent.sum(dim=-1) - q_pi) * team_alive
                    ).sum() / team_alive.sum().clamp_min(1.0)
                else:
                    # Independent / non-shared MASAC: teammates use current policy actions (detached)
                    pi_act_per_agent = (
                        torch.cat([pi_cont, pi_oh], dim=-1) if self.disc_dim > 0 else pi_cont
                    )
                    eye = self._agent_mask_eye.view(self.num_agents, 1, self.num_agents, 1)
                    cf_acts = torch.where(
                        eye,
                        pi_act_per_agent.unsqueeze(0),
                        pi_act_per_agent.unsqueeze(0).detach(),
                    ).reshape(self.num_agents, bsz, -1)
                    cf_state = state.unsqueeze(0).expand(self.num_agents, -1, -1)
                    cf_q_in = torch.cat([cf_state, cf_acts], dim=-1)

                    if self.share_critic:
                        l1_cf, l2_cf = self.critic(cf_q_in.reshape(self.num_agents * bsz, -1))
                        q_cf = torch.minimum(
                            self.critic.expected_q(l1_cf), self.critic.expected_q(l2_cf)
                        ).reshape(self.num_agents, bsz).transpose(0, 1)
                    else:
                        l1_cf, l2_cf = self.critic(cf_q_in)
                        q_cf = torch.minimum(
                            self.critic.expected_q(l1_cf), self.critic.expected_q(l2_cf)
                        )

                    m = alive.to(dtype=torch.float32)
                    if valid_sample is not None:
                        m = m * valid_sample.to(dtype=torch.float32).unsqueeze(-1)
                    per_agent_loss = ((per_agent_ent - q_cf) * m).sum(dim=0) / m.sum(dim=0).clamp_min(1.0)
                    actor_loss = per_agent_loss.mean()

                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                _clip_grad_norm_batched_or_global(
                    self._actor_params,
                    self.cfg.grad_clip_norm,
                    per_agent_dim0=not self.share_actor,
                    num_agents=self.num_agents,
                )
                self.actor_opt.step(actor_active)
                normalize_active_hyperdense_weights_(self.actor, actor_active)
            finally:
                self.critic.requires_grad_(True)

            # ---- 3. Branchless FP32 Masked Adam Temperature Updates ----
            with torch.no_grad():
                alive_f = alive.to(dtype=torch.float32)
                if valid_sample is not None:
                    alive_f = alive_f * valid_sample.to(dtype=torch.float32).unsqueeze(-1)

                err_c = -(log_pi_c.detach() + self.target_entropy_c)
                if self.share_actor:
                    cnt_c = alive_f.sum().view(1)
                    grad_c = (err_c * alive_f).sum().view(1) / cnt_c.clamp_min(1.0)
                else:
                    cnt_c = alive_f.sum(dim=0)
                    grad_c = (err_c * alive_f).sum(dim=0) / cnt_c.clamp_min(1.0)
                has_valid_c = cnt_c > 0.0
                if self.cfg.auto_alpha:
                    self.alpha_c_opt.step(self.log_alpha_c, grad_c, has_valid_c)

                ent_c_mean = (-log_pi_c.detach() * alive_f).sum() / alive_f.sum().clamp_min(1.0)

                if self.disc_dim > 0:
                    assert valid_disc is not None and log_pi_d is not None
                    assert self.log_alpha_d is not None and self.alpha_d_opt is not None
                    valid_count = valid_disc.sum(dim=-1)
                    multi_opt = alive & (valid_count > 1)
                    multi_f = multi_opt.to(dtype=torch.float32)
                    if valid_sample is not None:
                        multi_f = multi_f * valid_sample.to(dtype=torch.float32).unsqueeze(-1)

                    ent_d = -log_pi_d.detach()
                    target_ent_d = float(self.cfg.disc_entropy_ratio) * torch.log(
                        valid_count.to(dtype=torch.float32).clamp_min(1.0)
                    )
                    err_d = ent_d - target_ent_d
                    if self.share_actor:
                        cnt_d = multi_f.sum().view(1)
                        grad_d = (err_d * multi_f).sum().view(1) / cnt_d.clamp_min(1.0)
                    else:
                        cnt_d = multi_f.sum(dim=0)
                        grad_d = (err_d * multi_f).sum(dim=0) / cnt_d.clamp_min(1.0)
                    has_valid_d = cnt_d > 0.0
                    if self.cfg.auto_alpha:
                        self.alpha_d_opt.step(self.log_alpha_d, grad_d, has_valid_d)

                    ent_d_mean = (ent_d * multi_f).sum() / multi_f.sum().clamp_min(1.0)
                    alpha_d_mean = torch.exp(self.log_alpha_d).mean()

        with torch.no_grad():
            q1_mean = self.critic.expected_q(logits1).mean()
            q2_mean = self.critic.expected_q(logits2).mean()

        # ---- 4. Polyak EMA Target Critic Update ----
        polyak_active_distributional_(self._target_critic_params, self._critic_params, self.cfg.tau, critic_active)
        self.update_steps += 1

        return {
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "q1_mean": q1_mean.detach(),
            "q2_mean": q2_mean.detach(),
            "target_q_mean": target_q_scalar.detach().mean(),
            "alpha_c": torch.exp(self.log_alpha_c).detach().mean(),
            "alpha_d": alpha_d_mean.detach(),
            "entropy_c": ent_c_mean.detach(),
            "entropy_d": ent_d_mean.detach(),
            "rew_scale": self.rew_norm.get_scale().detach(),
            "actor_diagnostics_count": actor_diagnostics_count.detach(),
            "actor_diagnostics_measured": (actor_diagnostics_count > 0).detach(),
            "actor_component_tanh_grad_mean": actor_tanh_grad_mean.detach(),
            "actor_sat95": actor_sat95.detach(),
            "actor_sat99": actor_sat99.detach(),
            "actor_tanh_grad_mean": actor_tanh_grad_mean.detach(),
        }

    def actor_state_dict_cpu(self) -> Dict[str, object]:
        """Lightweight CPU snapshot of actor + obs_norm for async GPU 1 evaluation."""
        return {
            "_actor_contract": actor_contract(self),
            "actor": {k: v.detach().to("cpu", copy=True) for k, v in self.actor.state_dict().items()},
            "obs_norm": {k: v.detach().to("cpu", copy=True) for k, v in self.obs_norm.state_dict().items()},
        }

    def load_actor_state_dict(self, snapshot: Dict[str, object]) -> None:
        """Load lightweight actor + obs_norm snapshot onto ``self.device``."""
        validate_actor_snapshot(self, snapshot)
        if "actor" in snapshot and isinstance(snapshot["actor"], dict):
            self.actor.load_state_dict(
                {k: v.to(device=self.device, non_blocking=True) for k, v in snapshot["actor"].items()}
            )
            if "obs_norm" in snapshot:
                self.obs_norm.load_state_dict(
                    {k: v.to(device=self.device, non_blocking=True) for k, v in snapshot["obs_norm"].items()}
                )
        else:
            self.actor.load_state_dict(
                {k: v.to(device=self.device, non_blocking=True) for k, v in snapshot.items()},
                strict=False,
            )

    def save(self, path: Union[str, Path]) -> None:
        """Save model, normalizers, alpha masked Adam states, optimizers, config, and step."""
        ckpt = {
            "algo": "flash_masac_dist",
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
        """Load checkpoint (including normalizer states) onto ``self.device``."""
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        validate_native_checkpoint(self, ckpt, load_optimizers=load_optimizers)
        sd = ckpt["model_state_dict"]
        if "rew_norm.G_r" in sd and sd["rew_norm.G_r"].shape != self.rew_norm.G_r.shape:
            self.rew_norm.G_r = torch.zeros_like(sd["rew_norm.G_r"], device=self.device)
            self.rew_norm.num_envs = int(sd["rew_norm.G_r"].shape[0])
        self.load_state_dict(sd)
        if load_optimizers and "actor_opt" in ckpt and "critic_opt" in ckpt:
            self.actor_opt.load_state_dict(ckpt["actor_opt"])
            self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self.update_steps = int(ckpt.get("update_steps", 0))
        return ckpt
