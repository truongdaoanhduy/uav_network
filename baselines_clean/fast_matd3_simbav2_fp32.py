"""High-convergence strict IEEE-754 FP32 FastMATD3 + SimbaV2 + C51 learner.

Grounded in:
- FastTD3 (Seo et al., arXiv:2505.22642, 2025): distributional C51 critic,
  empirical observation normalization, return-scaled reward normalization,
  per-environment mixed exploration noise scales, large batch / low UTD.
- SimbaV2 (Lee et al., ICML 2025 Spotlight, arXiv:2502.15280): hyperspherical
  L2 normalization, ``HyperEmbedder`` (``c_shift=3.0``), bias-free orthogonal
  ``HyperDense``, learnable ``Scaler``, ``HyperLERPBlock`` (``expansion=4``),
  and post-step weight normalization onto the unit hypersphere.
- C51 Distributional RL (Bellemare et al., ICML 2017): 101-atom categorical
  return distribution with exact linear Bellman projection and Clipped Double-Q
  distribution selection.
- BenchMARL CTDE (Bettini et al., JMLR 2024): supports both ``share_param=True``
  and batched ``torch.bmm`` ``share_param=False`` independent agents, plus
  Neighbor82 hybrid continuous+discrete actions with safe masked Gumbel-Softmax
  (temperature annealing), deterministic masked argmax target, XY unit-disk
  projection, alive-masking, ``terminated``-only bootstrap, ``ZeroDriftMaskedAdamFP32``,
  ``torch._foreach_*`` Polyak EMA, ``try...finally`` critic grad freeze, and
  zero ``.item()`` host syncs inside ``update()``.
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
    c51_categorical_projection_deterministic,
    normalize_active_hyperdense_weights_,
    polyak_active_distributional_,
    project_active_cont_head_,
)

try:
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
    from matd3_benchmarl_fp32 import (
        Neighbor82ActionAdapter,
        _clip_grad_norm_batched_or_global,
        masked_st_gumbel_softmax,
    )
    from normalization_fp32 import (
        EmpiricalObsNormalizerFP32,
        ReturnScaledRewardNormalizerFP32,
    )


def l2normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Project activations onto the unit hypersphere along the last dimension."""
    return x / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + eps)


class HyperDense(nn.Module):
    """Bias-free orthogonal linear layer with hyperspherical row normalization."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.orthogonal_(self.weight, gain=1.0)
        self.normalize_parameters()

    @torch.no_grad()
    def normalize_parameters(self, eps: float = 1e-8) -> None:
        norm = torch.linalg.vector_norm(self.weight, dim=-1, keepdim=True).clamp_min(eps)
        self.weight.div_(norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, None)


class _BatchedHyperDense(nn.Module):
    """Batched bias-free orthogonal linear layer for ``K`` independent networks."""

    def __init__(self, num_nets: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.num_nets = int(num_nets)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        # Shape: (K, in_features, out_features) for single torch.bmm(x, weight)
        self.weight = nn.Parameter(
            torch.empty((self.num_nets, self.in_features, self.out_features), dtype=torch.float32)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            for k in range(self.num_nets):
                w_tmp = torch.empty((self.out_features, self.in_features), dtype=torch.float32)
                nn.init.orthogonal_(w_tmp, gain=1.0)
                self.weight[k].copy_(w_tmp.t())
        self.normalize_parameters()

    @torch.no_grad()
    def normalize_parameters(self, eps: float = 1e-8) -> None:
        # Normalize each output column (along in_features axis=1) to unit L2 norm
        norm = torch.linalg.vector_norm(self.weight, dim=1, keepdim=True).clamp_min(eps)
        self.weight.div_(norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (K, B, in_features) -> (K, B, out_features)
        return torch.bmm(x, self.weight)


class Scaler(nn.Module):
    """SimbaV2 learnable per-channel scaler (shared or batched across ``K`` nets)."""

    def __init__(
        self,
        dim: int,
        *,
        init: float = 1.0,
        scale: Optional[float] = None,
        num_nets: int = 0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.init = float(init)
        self.scale = (1.0 / math.sqrt(self.dim)) if scale is None else float(scale)
        self.num_nets = int(num_nets)
        self.forward_scale = self.init / self.scale

        if self.num_nets > 0:
            self.weight = nn.Parameter(
                torch.full((self.num_nets, 1, self.dim), self.scale, dtype=torch.float32)
            )
        else:
            self.weight = nn.Parameter(torch.full((self.dim,), self.scale, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (self.weight * self.forward_scale)


class HyperEmbedder(nn.Module):
    """SimbaV2 hyperspherical embedder: append ``c_shift`` -> L2 -> HyperDense -> Scaler -> L2."""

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

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.dense.normalize_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shift = torch.full((*x.shape[:-1], 1), self.c_shift, dtype=x.dtype, device=x.device)
        x = l2normalize(torch.cat([x, shift], dim=-1))
        x = self.dense(x)
        x = self.scaler(x)
        return l2normalize(x)


class HyperLERPBlock(nn.Module):
    """SimbaV2 hyperspherical linear interpolation residual block (``expansion=4``)."""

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
        h = F.relu(self.fc1(x))
        h = l2normalize(self.fc2(h))
        return l2normalize(residual + self.alpha_scaler(h - residual))


class _BatchedOutputLinear(nn.Module):
    """Batched final projection with bias for ``K`` independent networks."""

    def __init__(self, num_nets: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.num_nets = int(num_nets)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(
            torch.empty((self.num_nets, self.in_features, self.out_features), dtype=torch.float32)
        )
        self.bias = nn.Parameter(torch.zeros((self.num_nets, 1, self.out_features), dtype=torch.float32))
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class SimbaV2Actor(nn.Module):
    """SimbaV2 hyperspherical deterministic hybrid actor (shared or batched-independent)."""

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
        small_head_init: bool = False,
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.cont_dim = int(cont_dim)
        self.disc_dim = int(disc_dim)
        self.share_actor = bool(share_actor)
        out_dim = self.cont_dim + self.disc_dim
        num_nets = 0 if self.share_actor else self.num_agents
        in_dim = self.obs_dim + self.num_agents if self.share_actor else self.obs_dim

        self.embedder = HyperEmbedder(in_dim, hidden_dim, c_shift=c_shift, num_nets=num_nets)
        scaler_init = 1.0 / float(max(1, num_blocks + 1))
        self.blocks = nn.ModuleList(
            [
                HyperLERPBlock(
                    hidden_dim,
                    expansion=expansion,
                    scaler_init=scaler_init,
                    num_nets=num_nets,
                )
                for _ in range(int(num_blocks))
            ]
        )
        if self.share_actor:
            self.head: nn.Module = nn.Linear(hidden_dim, out_dim)
            self.register_buffer("_agent_eye", torch.eye(self.num_agents, dtype=torch.float32))
        else:
            self.head = _BatchedOutputLinear(self.num_agents, hidden_dim, out_dim)

        if small_head_init and self.cont_dim > 0:
            with torch.no_grad():
                if self.share_actor:
                    nn.init.uniform_(self.head.weight[: self.cont_dim, :], -3e-3, 3e-3)
                    nn.init.zeros_(self.head.bias[: self.cont_dim])
                else:
                    nn.init.uniform_(self.head.weight[:, :, : self.cont_dim], -3e-3, 3e-3)
                    nn.init.zeros_(self.head.bias[:, :, : self.cont_dim])

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.embedder.normalize_parameters()
        for blk in self.blocks:
            blk.normalize_parameters()

    @torch.no_grad()
    def cont_head_bound_norm(self) -> torch.Tensor:
        """Mean Cauchy-Schwarz bound ``||w_i||_2 + |b_i|`` over continuous head rows (0-D FP32)."""
        c = self.cont_dim
        if c <= 0:
            return torch.zeros((), dtype=torch.float32, device=self.head.weight.device)
        if self.share_actor:
            w_norm = torch.linalg.vector_norm(self.head.weight[:c, :], ord=2, dim=-1)
            b_abs = self.head.bias[:c].abs()
            return (w_norm + b_abs).mean()
        w_norm = torch.linalg.vector_norm(self.head.weight[:, :, :c], ord=2, dim=1)
        b_abs = self.head.bias[:, :, :c].squeeze(1).abs()
        return (w_norm + b_abs).mean()

    def forward(
        self, obs: torch.Tensor, *, return_pre_tanh: bool = False
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor],
    ]:
        bsz, n_ag, _ = obs.shape
        if self.share_actor:
            ids = self._agent_eye.unsqueeze(0).expand(bsz, -1, -1)
            x = torch.cat([obs, ids], dim=-1).reshape(bsz * n_ag, -1)
            h = self.embedder(x)
            for blk in self.blocks:
                h = blk(h)
            raw = self.head(h).reshape(bsz, n_ag, -1)
        else:
            x = obs.transpose(0, 1).contiguous()
            h = self.embedder(x)
            for blk in self.blocks:
                h = blk(h)
            raw = self.head(h).transpose(0, 1)

        pre_tanh = raw[..., : self.cont_dim]
        cont_tanh = torch.tanh(pre_tanh)
        disc_logits = raw[..., self.cont_dim :] if self.disc_dim > 0 else None
        if return_pre_tanh:
            return cont_tanh, disc_logits, pre_tanh
        return cont_tanh, disc_logits


class _SimbaV2CategoricalNet(nn.Module):
    """Single (or N-batched) SimbaV2 categorical value network outputting C51 logits."""

    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        num_blocks: int,
        expansion: int,
        c_shift: float,
        num_atoms: int,
        num_nets: int = 0,
    ) -> None:
        super().__init__()
        self.num_nets = int(num_nets)
        self.embedder = HyperEmbedder(in_dim, hidden_dim, c_shift=c_shift, num_nets=self.num_nets)
        scaler_init = 1.0 / float(max(1, num_blocks + 1))
        self.blocks = nn.ModuleList(
            [
                HyperLERPBlock(
                    hidden_dim,
                    expansion=expansion,
                    scaler_init=scaler_init,
                    num_nets=self.num_nets,
                )
                for _ in range(int(num_blocks))
            ]
        )
        if self.num_nets > 0:
            self.head: nn.Module = _BatchedOutputLinear(self.num_nets, hidden_dim, num_atoms)
        else:
            self.head = nn.Linear(hidden_dim, num_atoms)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.embedder.normalize_parameters()
        for blk in self.blocks:
            blk.normalize_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedder(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class TwinSimbaV2C51Critic(nn.Module):
    """Twin distributional C51 centralized critics with SimbaV2 hyperspherical backbones."""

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
        num_nets = 0 if self.share_critic else self.num_agents

        self.q1 = _SimbaV2CategoricalNet(
            in_dim=q_in_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            expansion=expansion,
            c_shift=c_shift,
            num_atoms=num_atoms,
            num_nets=num_nets,
        )
        self.q2 = _SimbaV2CategoricalNet(
            in_dim=q_in_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            expansion=expansion,
            c_shift=c_shift,
            num_atoms=num_atoms,
            num_nets=num_nets,
        )
        self.register_buffer(
            "support",
            torch.linspace(self.v_min, self.v_max, self.num_atoms, dtype=torch.float32),
        )

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.q1.normalize_parameters()
        self.q2.normalize_parameters()

    def _prepare_input(self, q_in: torch.Tensor) -> torch.Tensor:
        if self.share_critic:
            return q_in
        if q_in.ndim == 2:
            return q_in.unsqueeze(0).expand(self.num_agents, -1, -1).contiguous()
        return q_in

    def forward(self, q_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits1, logits2)`` with shape ``(B, M)`` or ``(B, N, M)``."""
        x = self._prepare_input(q_in)
        l1 = self.q1(x)
        l2 = self.q2(x)
        if not self.share_critic:
            l1 = l1.transpose(0, 1)
            l2 = l2.transpose(0, 1)
        return l1, l2

    def q1_logits(self, q_in: torch.Tensor) -> torch.Tensor:
        x = self._prepare_input(q_in)
        l1 = self.q1(x)
        return l1 if self.share_critic else l1.transpose(0, 1)

    def expected_q(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return (probs * self.support).sum(dim=-1)


def c51_categorical_projection(
    target_probs: torch.Tensor,
    rewards: torch.Tensor,
    not_terminated: torch.Tensor,
    support: torch.Tensor,
    *,
    gamma: float,
    v_min: float,
    v_max: float,
) -> torch.Tensor:
    """Exact strict-FP32 C51 Cramér-projected distributional Bellman target.

    Args:
        target_probs: ``(..., M)`` target next-state atom probabilities.
        rewards: ``(...,)`` scaled FP32 rewards.
        not_terminated: ``(...,)`` FP32 ``(1.0 - terminated)`` bootstrap mask.
        support: ``(M,)`` uniformly spaced atom values in ``[v_min, v_max]``.

    Returns:
        Projected categorical distribution ``(..., M)`` summing to 1.0.
    """
    num_atoms = support.shape[0]
    delta_z = (float(v_max) - float(v_min)) / float(num_atoms - 1)

    batch_shape = target_probs.shape[:-1]
    flat_probs = target_probs.reshape(-1, num_atoms)
    flat_rew = torch.broadcast_to(rewards, batch_shape).reshape(-1, 1)
    flat_not_term = torch.broadcast_to(not_terminated, batch_shape).reshape(-1, 1)

    tz = (flat_rew + float(gamma) * flat_not_term * support.unsqueeze(0)).clamp(
        float(v_min), float(v_max)
    )
    b = (tz - float(v_min)) / delta_z
    l = b.floor().to(dtype=torch.int64).clamp(0, num_atoms - 1)
    u = b.ceil().to(dtype=torch.int64).clamp(0, num_atoms - 1)

    # Exact interpolation weights: when l == u, u_weight == 0 and l_weight == 1 (zero mass loss)
    u_weight = b - l.to(dtype=torch.float32)
    l_weight = 1.0 - u_weight

    proj = torch.zeros_like(flat_probs)
    proj.scatter_add_(dim=-1, index=l, src=flat_probs * l_weight)
    proj.scatter_add_(dim=-1, index=u, src=flat_probs * u_weight)
    return proj.reshape_as(target_probs)


def _foreach_polyak_ema(
    target_params: Sequence[torch.Tensor],
    source_params: Sequence[torch.Tensor],
    tau: float,
) -> None:
    """Zero-sync ``torch._foreach_*`` Polyak EMA update."""
    with torch.no_grad():
        torch._foreach_mul_(target_params, 1.0 - float(tau))
        torch._foreach_add_(target_params, source_params, alpha=float(tau))


@dataclass
class FastMATD3SimbaV2Config:
    """Configuration for ``FastMATD3SimbaV2FP32``."""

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
    share_param: bool = True
    share_actor: Optional[bool] = None
    share_critic: Optional[bool] = None
    counterfactual_actor: bool = False
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    policy_delay: int = 2
    std_min: float = 0.05
    std_max: float = 0.5
    target_policy_noise: float = 0.2
    noise_clip: float = 0.5
    gumbel_tau_start: float = 1.0
    gumbel_tau_end: float = 0.3
    gumbel_tau_anneal_steps: int = 50_000
    obs_norm_eps: float = 1e-2
    obs_norm_clip: float = 10.0
    use_obs_norm: bool = True
    use_reward_norm: bool = True
    reward_norm_g_max: float = 10.0
    reward_norm_eps: float = 1e-8
    grad_clip_norm: float = 10.0
    motion_dim: int = 2
    alive_obs_idx: Optional[int] = 9
    project_xy: bool = True
    power_cap_w: float = 0.5
    p_min_w: float = 0.025
    p_max_w: float = 0.5
    silent_idx: int = 0
    fixed_rf_power_w: Optional[Tuple[Optional[float], ...]] = None
    # V399 anti-saturation, warmup & determinism upgrades (vanilla defaults preserve V398)
    preset: str = "vanilla"
    actor_head_bound_max: Optional[float] = None
    critic_warmup_updates: Optional[int] = None
    deterministic_c51: Optional[bool] = None
    small_head_init: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.preset not in ("vanilla", "v399_stable"):
            raise ValueError(f"Unsupported FastMATD3SimbaV2 preset: {self.preset!r}")
        stable = self.preset == "v399_stable"
        for name, value in dict(actor_head_bound_max=2.5 if stable else 0.0,
                                critic_warmup_updates=100 if stable else 0,
                                deterministic_c51=stable, small_head_init=stable).items():
            if getattr(self, name) is None:
                setattr(self, name, value)
        if not math.isfinite(float(self.actor_head_bound_max)) or self.actor_head_bound_max < 0:
            raise ValueError("actor_head_bound_max must be finite and nonnegative")
        if isinstance(self.critic_warmup_updates, bool) or not isinstance(self.critic_warmup_updates, int) or self.critic_warmup_updates < 0:
            raise ValueError("critic_warmup_updates must be a nonnegative int")
        if not isinstance(self.deterministic_c51, bool) or not isinstance(self.small_head_init, bool):
            raise ValueError("deterministic_c51 and small_head_init must be bool")


class FastMATD3SimbaV2FP32(nn.Module):
    """High-convergence strict-FP32 FastMATD3 + SimbaV2 + C51 learner."""

    def __init__(
        self,
        config: Optional[FastMATD3SimbaV2Config] = None,
        *,
        device: Union[str, torch.device] = "cuda",
        **kwargs,
    ) -> None:
        super().__init__()
        if config is None:
            config = FastMATD3SimbaV2Config(**kwargs)
        else:
            merged = asdict(config)
            # Changing preset explicitly resets its defaults; explicit kwargs win.
            if "preset" in kwargs and kwargs["preset"] != config.preset:
                for name in ("actor_head_bound_max", "critic_warmup_updates",
                             "small_head_init", "deterministic_c51"):
                    merged[name] = None
            merged.update(kwargs)
            config = FastMATD3SimbaV2Config(**merged)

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

        self.register_buffer("_learned_cont_mask",
            torch.tensor(self.adapter.learned_cont_mask, dtype=torch.float32, device=self.device),
            persistent=False)

        self.act_dim_per_agent = self.cont_dim + self.disc_dim
        self.state_dim = self.num_agents * self.obs_dim + self.privileged_dim
        self.q_in_dim = self.state_dim + self.num_agents * self.act_dim_per_agent

        # Integrated strict-FP32 GPU normalizers (raw obs stays in replay!)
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

        self.actor = SimbaV2Actor(
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            hidden_dim=config.actor_hidden_dim,
            num_blocks=config.actor_num_blocks,
            expansion=config.expansion,
            c_shift=config.c_shift,
            share_actor=self.share_actor,
            small_head_init=bool(config.small_head_init),
        )
        if float(config.actor_head_bound_max) > 0.0:
            project_active_cont_head_(
                self.actor.head, self.cont_dim, float(config.actor_head_bound_max)
            )
        self.target_actor = copy.deepcopy(self.actor)
        self.target_actor.requires_grad_(False)

        self.critic = TwinSimbaV2C51Critic(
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

        # Per-environment mixed exploration noise scales [std_min, std_max]
        init_noise = torch.empty((int(config.num_envs),), dtype=torch.float32).uniform_(
            float(config.std_min), float(config.std_max)
        )
        self.register_buffer("env_noise_scales", init_noise)
        self.register_buffer(
            "_agent_mask_eye",
            torch.eye(self.num_agents, dtype=torch.bool),
        )
        self.register_buffer(
            "head_bound_activation_count",
            torch.zeros((), dtype=torch.int64),
        )
        pending_shape = () if self.share_critic else (self.num_agents,)
        self.register_buffer(
            "_pending_critic_mask",
            torch.zeros(pending_shape, dtype=torch.bool),
        )

        self.to(device=self.device, dtype=torch.float32)

        # Track2 guarded optimizer: zero momentum/step/parameter drift for
        # inactive agents, and all-invalid replay. Unfused: benchmark on T4.
        self.actor_opt = ZeroDriftMaskedAdamFP32(
            self.actor.parameters(), lr=float(config.actor_lr),
            num_agents=0 if self.share_actor else self.num_agents,
        )
        self.critic_opt = ZeroDriftMaskedAdamFP32(
            self.critic.parameters(), lr=float(config.critic_lr),
            num_agents=0 if self.share_critic else self.num_agents,
        )

        self._actor_params = tuple(self.actor.parameters())
        self._target_actor_params = tuple(self.target_actor.parameters())
        self._critic_params = tuple(self.critic.parameters())
        self._target_critic_params = tuple(self.target_critic.parameters())
        self.update_steps: int = 0

    @property
    def current_gumbel_tau(self) -> float:
        """Linearly/exponentially annealed Gumbel-Softmax temperature (host int math)."""
        t0 = float(self.cfg.gumbel_tau_start)
        t1 = float(self.cfg.gumbel_tau_end)
        steps = int(self.cfg.gumbel_tau_anneal_steps)
        if steps <= 0 or t0 <= t1:
            return t1
        eff_steps = max(0, int(self.update_steps) - int(self.cfg.critic_warmup_updates))
        frac = min(1.0, float(eff_steps) / float(steps))
        return t0 + (t1 - t0) * frac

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

    @torch.no_grad()
    def reset_exploration_noise(self, done: torch.Tensor) -> None:
        """Resample per-env mixed exploration noise on ``done`` via ``torch.where`` (zero syncs)."""
        done_b = done.to(device=self.device, dtype=torch.bool).reshape(-1)
        if done_b.shape[0] != self.env_noise_scales.shape[0]:
            self.env_noise_scales = torch.empty(
                (done_b.shape[0],), dtype=torch.float32, device=self.device
            ).uniform_(float(self.cfg.std_min), float(self.cfg.std_max))
            return
        fresh = torch.empty_like(self.env_noise_scales).uniform_(
            float(self.cfg.std_min), float(self.cfg.std_max)
        )
        self.env_noise_scales.copy_(torch.where(done_b, fresh, self.env_noise_scales))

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
        """Select actions for ``(B, N, obs_dim)`` with zero CPU-GPU syncs."""
        obs_f32 = obs.to(device=self.device, dtype=torch.float32)
        # Extract alive & valid route masks from RAW obs before normalization!
        alive = self.adapter.get_alive_mask(obs_f32, alive_mask)
        obs_in = self._norm_obs(obs_f32)
        cont_raw, disc_logits = self.actor(obs_in)

        if explore:
            if noise_scale is None:
                bsz = obs_f32.shape[0]
                if self.env_noise_scales.shape[0] != bsz:
                    scale_t = torch.empty((bsz,), dtype=torch.float32, device=self.device).uniform_(
                        float(self.cfg.std_min), float(self.cfg.std_max)
                    )
                else:
                    scale_t = self.env_noise_scales
                scale_t = scale_t.view(bsz, 1, 1)
                cont_raw = (cont_raw + torch.randn_like(cont_raw) * scale_t).clamp(-1.0, 1.0)
            elif isinstance(noise_scale, torch.Tensor):
                scale_t = noise_scale.to(device=self.device, dtype=torch.float32)
                while scale_t.ndim < cont_raw.ndim:
                    scale_t = scale_t.unsqueeze(-1)
                cont_raw = (cont_raw + torch.randn_like(cont_raw) * scale_t).clamp(-1.0, 1.0)
            elif float(noise_scale) > 0.0:
                cont_raw = (cont_raw + torch.randn_like(cont_raw) * float(noise_scale)).clamp(-1.0, 1.0)

        act_cont = self.adapter.apply_continuous(cont_raw, alive)
        if self.disc_dim == 0:
            return act_cont, None

        assert disc_logits is not None
        valid_disc = self.adapter.get_valid_disc_mask(obs_f32, alive, valid_disc_mask)
        y_st, idx = masked_st_gumbel_softmax(
            disc_logits,
            valid_disc,
            tau=self.current_gumbel_tau,
            add_gumbel_noise=explore,
        )
        _, idx = self.adapter.apply_discrete_dead_mask(y_st, idx, alive)
        return act_cont, idx.to(dtype=torch.uint8)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Perform one strict-FP32, zero-sync FastMATD3+SimbaV2+C51 update step."""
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
        # Masks MUST come from raw observations
        alive = self.adapter.get_alive_mask(obs_raw, batch.get("alive_mask", None))
        next_alive = self.adapter.get_alive_mask(next_obs_raw, batch.get("next_alive_mask", None))
        valid_agent = alive & (valid_sample.to(torch.bool).unsqueeze(-1)
                               if valid_sample is not None else torch.ones_like(alive))
        live_world = valid_agent.any(dim=-1)
        actor_active = (live_world.any() if self.share_actor else valid_agent.any(dim=0))
        critic_active_base = (live_world.any() if self.share_critic else valid_agent.any(dim=0))
        critic_active = critic_active_base


        # On-the-fly normalization (raw obs/rewards remain immutable in replay)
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

        # ---- 1. Distributional C51 Critic Update ----
        with torch.no_grad():
            next_cont_raw, next_disc_logits = self.target_actor(next_obs)
            noise = (
                torch.randn_like(next_cont_raw) * float(self.cfg.target_policy_noise)
            ).clamp(-float(self.cfg.noise_clip), float(self.cfg.noise_clip))
            next_cont = self.adapter.apply_continuous(
                (next_cont_raw + noise).clamp(-1.0, 1.0), next_alive
            )

            if self.disc_dim > 0:
                assert next_disc_logits is not None
                next_valid_disc = self.adapter.get_valid_disc_mask(
                    next_obs_raw, next_alive, batch.get("next_valid_disc_mask", None)
                )
                # Deterministic masked argmax for target discrete action
                masked_next_logits = next_disc_logits.masked_fill(~next_valid_disc, -1e9)
                next_idx = masked_next_logits.argmax(dim=-1)
                next_oh = F.one_hot(next_idx, self.disc_dim).to(dtype=torch.float32)
                next_oh, _ = self.adapter.apply_discrete_dead_mask(next_oh, next_idx, next_alive)
            else:
                next_oh = None

            next_joint_act = self._pack_joint_action(next_cont, next_oh)
            next_q_in = torch.cat([next_state, next_joint_act], dim=-1)
            t_logits1, t_logits2 = self.target_critic(next_q_in)
            t_probs1 = F.softmax(t_logits1, dim=-1)
            t_probs2 = F.softmax(t_logits2, dim=-1)
            tq1 = (t_probs1 * self.target_critic.support).sum(dim=-1)
            tq2 = (t_probs2 * self.target_critic.support).sum(dim=-1)

            # Clipped Double-Q distribution selection
            use_q1 = (tq1 <= tq2).unsqueeze(-1)
            target_next_probs = torch.where(use_q1, t_probs1, t_probs2)
            target_q_scalar = torch.minimum(tq1, tq2)

            # Terminated ONLY (never truncated)
            not_term = 1.0 - terminated
            if not self.share_critic:
                rew_t = reward.unsqueeze(-1) if reward.ndim == 1 else reward
                not_term_t = not_term.unsqueeze(-1)
            else:
                rew_t = reward.mean(dim=-1) if reward.ndim == 2 else reward
                not_term_t = not_term

            if self.cfg.deterministic_c51 or torch.are_deterministic_algorithms_enabled():
                target_dist = c51_categorical_projection_deterministic(
                    target_next_probs,
                    rew_t,
                    not_term_t,
                    self.cfg.gamma,
                    self.target_critic.support,
                    self.cfg.v_min,
                    self.cfg.v_max,
                )
            else:
                target_dist = c51_categorical_projection(
                    target_next_probs,
                    rew_t,
                    not_term_t,
                    self.target_critic.support,
                    gamma=self.cfg.gamma,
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
        _clip_grad_norm_batched_or_global(
            self._critic_params,
            self.cfg.grad_clip_norm,
            per_agent_dim0=not self.share_critic,
            num_agents=self.num_agents,
        )
        self.critic_opt.step(critic_active)
        normalize_active_hyperdense_weights_(self.critic, critic_active)
        self._pending_critic_mask.bitwise_or_(critic_active)

        self.update_steps += 1
        actor_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_diagnostics_count = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_sat95 = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_sat99 = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_tanh_grad_mean = torch.zeros((), dtype=torch.float32, device=self.device)

        # ---- 2. Delayed Actor & Polyak Target Update ----
        if self.update_steps % int(self.cfg.policy_delay) == 0:
            if self.update_steps > int(self.cfg.critic_warmup_updates):
                self.critic.requires_grad_(False)
                try:
                    pi_cont_raw, pi_disc_logits, pi_pre_tanh = self.actor(obs, return_pre_tanh=True)
                    with torch.no_grad():
                        abs_z = pi_pre_tanh.detach().abs()
                        m_sat = (valid_agent.to(dtype=torch.float32).unsqueeze(-1)
                                 * self._learned_cont_mask.view(1, 1, -1))
                        actor_diagnostics_count = m_sat.sum()
                        denom_sat = actor_diagnostics_count.clamp_min(1.0)
                        actor_sat95 = ((abs_z > 1.8317808).to(dtype=torch.float32) * m_sat).sum() / denom_sat
                        actor_sat99 = ((abs_z > 2.6466524).to(dtype=torch.float32) * m_sat).sum() / denom_sat
                        actor_tanh_grad_mean = ((1.0 - pi_cont_raw.detach().square()) * m_sat).sum() / denom_sat
                    pi_cont = self.adapter.apply_continuous(pi_cont_raw, alive)

                    if self.disc_dim > 0:
                        assert pi_disc_logits is not None
                        valid_disc = self.adapter.get_valid_disc_mask(
                            obs_raw, alive, batch.get("valid_disc_mask", None)
                        )
                        pi_oh, pi_idx = masked_st_gumbel_softmax(
                            pi_disc_logits,
                            valid_disc,
                            tau=self.current_gumbel_tau,
                            add_gumbel_noise=True,
                        )
                        pi_oh, _ = self.adapter.apply_discrete_dead_mask(pi_oh, pi_idx, alive)
                        pi_act_per_agent = torch.cat([pi_cont, pi_oh], dim=-1)
                        replay_act_per_agent = torch.cat([act_cont, act_disc_oh], dim=-1)
                    else:
                        pi_act_per_agent = pi_cont
                        replay_act_per_agent = act_cont

                    use_counterfactual = (
                        (not self.share_actor)
                        or (not self.share_critic)
                        or self.cfg.counterfactual_actor
                    )

                    if not use_counterfactual:
                        pi_joint = pi_act_per_agent.reshape(bsz, -1)
                        q1_pi = self.critic.expected_q(
                            self.critic.q1_logits(torch.cat([state, pi_joint], dim=-1))
                        )
                        team_alive = alive.any(dim=-1).to(dtype=torch.float32)
                        if valid_sample is not None:
                            team_alive = team_alive * valid_sample.to(dtype=torch.float32)
                        actor_loss = -(q1_pi * team_alive).sum() / team_alive.sum().clamp_min(1.0)
                    else:
                        eye = self._agent_mask_eye.view(self.num_agents, 1, self.num_agents, 1)
                        cf_acts = torch.where(
                            eye,
                            pi_act_per_agent.unsqueeze(0),
                            replay_act_per_agent.unsqueeze(0).detach(),
                        ).reshape(self.num_agents, bsz, -1)
                        cf_state = state.unsqueeze(0).expand(self.num_agents, -1, -1)
                        cf_q_in = torch.cat([cf_state, cf_acts], dim=-1)

                        if self.share_critic:
                            q1_cf = self.critic.expected_q(
                                self.critic.q1_logits(cf_q_in.reshape(self.num_agents * bsz, -1))
                            ).reshape(self.num_agents, bsz).transpose(0, 1)
                        else:
                            q1_cf = self.critic.expected_q(self.critic.q1_logits(cf_q_in))

                        m = alive.to(dtype=torch.float32)
                        if valid_sample is not None:
                            m = m * valid_sample.to(dtype=torch.float32).unsqueeze(-1)
                        per_agent_loss = -(q1_cf * m).sum(dim=0) / m.sum(dim=0).clamp_min(1.0)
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
                    if float(self.cfg.actor_head_bound_max) > 0.0:
                        activated = project_active_cont_head_(
                            self.actor.head,
                            self.cont_dim,
                            float(self.cfg.actor_head_bound_max),
                            active_mask=actor_active,
                        )
                        self.head_bound_activation_count.add_(activated)
                finally:
                    self.critic.requires_grad_(True)

                polyak_active_distributional_(self._target_actor_params, self._actor_params, self.cfg.tau, actor_active)

            polyak_active_distributional_(
                self._target_critic_params,
                self._critic_params,
                self.cfg.tau,
                self._pending_critic_mask,
            )
            self._pending_critic_mask.zero_()

        with torch.no_grad():
            q1_mean = self.critic.expected_q(logits1).mean()
            q2_mean = self.critic.expected_q(logits2).mean()

        return {
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "q1_mean": q1_mean.detach(),
            "q2_mean": q2_mean.detach(),
            "target_q_mean": target_q_scalar.detach().mean(),
            "rew_scale": self.rew_norm.get_scale().detach(),
            "actor_diagnostics_count": actor_diagnostics_count.detach(),
            "actor_diagnostics_measured": (actor_diagnostics_count > 0).detach(),
            "actor_component_tanh_grad_mean": actor_tanh_grad_mean.detach(),
            "actor_sat95": actor_sat95.detach(),
            "actor_sat99": actor_sat99.detach(),
            "actor_tanh_grad_mean": actor_tanh_grad_mean.detach(),
            "actor_cont_head_norm": self.actor.cont_head_bound_norm().detach(),
            "head_bound_activations": self.head_bound_activation_count.detach(),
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
        """Save model, normalizers, exploration noise scales, optimizers, config, and step."""
        ckpt = {
            "algo": "fast_matd3_simbav2",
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
        # Resize dynamic per-env buffers if checkpoint was saved with different num_envs
        if "rew_norm.G_r" in sd and sd["rew_norm.G_r"].shape != self.rew_norm.G_r.shape:
            self.rew_norm.G_r = torch.zeros_like(sd["rew_norm.G_r"], device=self.device)
            self.rew_norm.num_envs = int(sd["rew_norm.G_r"].shape[0])
        if "env_noise_scales" in sd and sd["env_noise_scales"].shape != self.env_noise_scales.shape:
            self.env_noise_scales = torch.zeros_like(sd["env_noise_scales"], device=self.device)
        if "head_bound_activation_count" not in sd:
            sd = dict(sd)
            sd["head_bound_activation_count"] = torch.zeros_like(self.head_bound_activation_count)
        if "_pending_critic_mask" not in sd:
            sd = dict(sd)
            sd["_pending_critic_mask"] = torch.zeros_like(self._pending_critic_mask)
        self.load_state_dict(sd)
        if load_optimizers and "actor_opt" in ckpt and "critic_opt" in ckpt:
            self.actor_opt.load_state_dict(ckpt["actor_opt"])
            self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self.update_steps = int(ckpt.get("update_steps", 0))
        return ckpt
