"""Canonical strict-FP32, zero-sync MASAC baseline (BenchMARL MASAC + FlashSAC).

Architecture locked by Adjudicators 2C & 3C:
- Pure IEEE-754 FP32 (no FP16/AMP).
- Supports both ``share_param=True`` (shared actor + shared twin critic) and
  ``share_param=False`` (batched ``torch.bmm`` independent actors & twin critics with
  ZERO Python loops over ``N`` agents).
- Supports pure continuous (``disc_dim=0``) and Neighbor82 hybrid (``cont_dim=4 or 5``,
  ``disc_dim=8``) action spaces:
  * ``TanhNormal`` continuous policy with ``LOG_STD_MIN=-5.0, LOG_STD_MAX=2.0`` and exact
    Jacobian ``2 * (ln 2 - u - softplus(-2u))`` (no XY disk-projection Jacobian distortion).
  * Masked ``Categorical`` discrete policy with exact safe entropy
    ``-torch.where(valid, probs * log_probs, 0.0).sum(-1)`` and safe masked ST-Gumbel-Softmax
    for differentiable critic evaluation.
- Twin centralized critics with unified loss ``MSE(Q1, y) + MSE(Q2, y)`` and joint team
  entropy sum over alive agents in the soft Bellman target.
- ``BranchlessMaskedAdamFP32`` for ``log_alpha_c`` and ``log_alpha_d``: elementwise
  ``torch.where(has_valid_samples, new, old)`` in pure FP32 — ZERO host syncs and ZERO
  momentum drift when ``valid_count == 1`` (single-option states) or all agents are dead.
- Proper ``terminated``-only bootstrap, ``try...finally`` critic grad freeze,
  ``torch._foreach_*`` Polyak EMA, ``ZeroDriftMaskedAdamFP32``, zero ``.item()`` in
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

try:
    from .matd3_benchmarl_fp32 import (
        Neighbor82ActionAdapter,
        _BatchedEnsembleMLP,
        _SharedMLP,
        _TwinCentralizedCritic,
        _clip_grad_norm_batched_or_global,
        _foreach_polyak_update,
        masked_st_gumbel_softmax,
    )
    from .normalization_fp32 import (
        EmpiricalObsNormalizerFP32,
        ReturnScaledRewardNormalizerFP32,
    )
except ImportError:
    from matd3_benchmarl_fp32 import (
        Neighbor82ActionAdapter,
        _BatchedEnsembleMLP,
        _SharedMLP,
        _TwinCentralizedCritic,
        _clip_grad_norm_batched_or_global,
        _foreach_polyak_update,
        masked_st_gumbel_softmax,
    )
    from normalization_fp32 import (
        EmpiricalObsNormalizerFP32,
        ReturnScaledRewardNormalizerFP32,
    )

LOG_STD_MIN: float = -5.0
LOG_STD_MAX: float = 2.0
_LOG_2: float = math.log(2.0)
_LOG_2PI: float = math.log(2.0 * math.pi)


def radial_tanh_squash_and_log_det(
    u_xy: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact bijective 2D radial-tanh map R^2 -> B_2(0, 1) and FP32-safe log|det J(u)|."""
    r2 = (u_xy * u_xy).sum(dim=-1, keepdim=True)
    small = r2 <= 1e-8  # r <= 1e-4
    # Mask before sqrt so backward() never evaluates d/dx sqrt(x) at x = 0
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(r2), r2))
    tanh_r = torch.tanh(r_safe)
    scale = torch.where(
        small,
        1.0 - r2 / 3.0 + (2.0 / 15.0) * (r2 * r2),
        tanh_r / r_safe,
    )
    a_xy = u_xy * scale

    log_tanh_over_r = torch.where(
        small,
        -r2 / 3.0 + (7.0 / 90.0) * (r2 * r2),
        torch.log(tanh_r.clamp_min(1e-12)) - torch.log(r_safe),
    )
    log_sech2 = torch.where(
        small,
        -r2 + (1.0 / 6.0) * (r2 * r2),
        2.0 * (_LOG_2 - r_safe - F.softplus(-2.0 * r_safe)),
    )
    log_det_xy = (log_tanh_over_r + log_sech2).squeeze(-1)
    return a_xy, log_det_xy


class BranchlessMaskedAdamFP32(nn.Module):
    """Zero-sync, strict-FP32 masked Adam optimizer for temperature parameters.

    Updates ``m``, ``v``, ``step``, and ``param`` elementwise via
    ``torch.where(has_valid_samples, new_val, old_val)`` so parameters with no valid
    samples (e.g., ``valid_count == 1`` single-option discrete states or dead agents)
    experience ZERO momentum drift and ZERO bias-correction step advance, with ZERO
    CPU-GPU synchronization.
    """

    def __init__(
        self,
        shape: Tuple[int, ...],
        *,
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        min_val: float = -10.0,
        max_val: float = 2.0,
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        super().__init__()
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.min_val = float(min_val)
        self.max_val = float(max_val)

        dev = torch.device(device)
        self.register_buffer("m", torch.zeros(shape, dtype=torch.float32, device=dev))
        self.register_buffer("v", torch.zeros(shape, dtype=torch.float32, device=dev))
        self.register_buffer("step_count", torch.zeros(shape, dtype=torch.float32, device=dev))
        self.register_buffer("_beta1_t", torch.tensor(self.beta1, dtype=torch.float32, device=dev))
        self.register_buffer("_beta2_t", torch.tensor(self.beta2, dtype=torch.float32, device=dev))

    @torch.no_grad()
    def step(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        has_valid_samples: torch.Tensor,
    ) -> None:
        """Apply one branchless FP32 Adam step masked by ``has_valid_samples``."""
        mask = has_valid_samples.to(device=param.device, dtype=torch.bool)
        g = torch.where(mask, grad.to(dtype=torch.float32), torch.zeros_like(param))

        new_step = self.step_count + 1.0
        new_m = self.beta1 * self.m + (1.0 - self.beta1) * g
        new_v = self.beta2 * self.v + (1.0 - self.beta2) * (g * g)

        bc1 = (1.0 - torch.pow(self._beta1_t, new_step)).clamp_min(1e-12)
        bc2 = (1.0 - torch.pow(self._beta2_t, new_step)).clamp_min(1e-12)
        m_hat = new_m / bc1
        v_hat = new_v / bc2

        candidate = (param - self.lr * m_hat / (torch.sqrt(v_hat) + self.eps)).clamp(
            self.min_val, self.max_val
        )

        self.step_count.copy_(torch.where(mask, new_step, self.step_count))
        self.m.copy_(torch.where(mask, new_m, self.m))
        self.v.copy_(torch.where(mask, new_v, self.v))
        param.copy_(torch.where(mask, candidate, param))


class _MASACActor(nn.Module):
    """Unified shared or batched-independent stochastic hybrid actor."""

    def __init__(
        self,
        *,
        num_agents: int,
        obs_dim: int,
        cont_dim: int,
        disc_dim: int,
        hidden_dims: Sequence[int],
        share_actor: bool,
        use_layer_norm: bool = False,
        small_head_init: bool = False,
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.cont_dim = int(cont_dim)
        self.disc_dim = int(disc_dim)
        self.share_actor = bool(share_actor)
        out_dim = 2 * self.cont_dim + self.disc_dim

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

    def forward(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Return ``(mean, log_std, disc_logits)`` in strict FP32."""
        bsz, n_ag, _ = obs.shape
        if self.share_actor:
            ids = self._agent_eye.unsqueeze(0).expand(bsz, -1, -1)
            inp = torch.cat([obs, ids], dim=-1).reshape(bsz * n_ag, -1)
            raw = self.mlp(inp).reshape(bsz, n_ag, -1)
        else:
            raw = self.mlp(obs.transpose(0, 1).contiguous()).transpose(0, 1)

        mean = raw[..., : self.cont_dim]
        log_std = raw[..., self.cont_dim : 2 * self.cont_dim].clamp(LOG_STD_MIN, LOG_STD_MAX)
        disc_logits = raw[..., 2 * self.cont_dim :] if self.disc_dim > 0 else None
        return mean, log_std, disc_logits


_MASAC_PRESET_DEFAULTS: Dict[str, Dict[str, object]] = {
    "vanilla": {
        "use_layer_norm": False,
        "use_obs_norm": False,
        "use_reward_norm": False,
        "critic_warmup_updates": 0,
        "small_head_init": False,
    },
    "q1_layernorm": {
        "use_layer_norm": True,
        "use_obs_norm": True,
        "use_reward_norm": True,
        "critic_warmup_updates": 100,
        "small_head_init": True,
    },
}


@dataclass
class MASACConfig:
    """Configuration for ``CanonicalMASACFP32``."""

    num_agents: int = 6
    obs_dim: int = 90
    cont_dim: int = 4
    disc_dim: int = 8
    privileged_dim: int = 0
    hidden_dims: Tuple[int, ...] = (256, 256)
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
    grad_clip_norm: float = 10.0
    # Preset: "vanilla" (exact V398 backward-compatible defaults) or "q1_layernorm".
    preset: str = "vanilla"
    use_layer_norm: Optional[bool] = None
    use_obs_norm: Optional[bool] = None
    use_reward_norm: Optional[bool] = None
    critic_warmup_updates: Optional[int] = None
    small_head_init: Optional[bool] = None
    obs_norm_eps: float = 1e-2
    obs_norm_clip: float = 10.0
    reward_norm_g_max: float = 10.0
    reward_norm_eps: float = 1e-8
    num_envs: int = 1024
    motion_dim: int = 2
    alive_obs_idx: Optional[int] = 9
    power_cap_w: float = 0.5
    p_min_w: float = 0.025
    p_max_w: float = 0.5
    silent_idx: int = 0
    fixed_rf_power_w: Optional[Tuple[Optional[float], ...]] = None
    xy_geometry: str = "box"

    def __post_init__(self) -> None:
        if self.preset not in _MASAC_PRESET_DEFAULTS:
            raise ValueError(
                f"preset must be one of {tuple(_MASAC_PRESET_DEFAULTS)}, got {self.preset!r}"
            )
        defaults = _MASAC_PRESET_DEFAULTS[self.preset]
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


class CanonicalMASACFP32(nn.Module):
    """Canonical strict-FP32, zero-sync MASAC learner (BenchMARL + FlashSAC)."""

    def __init__(
        self,
        config: Optional[MASACConfig] = None,
        *,
        device: Union[str, torch.device] = "cuda",
        **kwargs,
    ) -> None:
        super().__init__()
        if config is None:
            config = MASACConfig(**kwargs)
        elif kwargs:
            merged = asdict(config)
            merged.update(kwargs)
            config = MASACConfig(**merged)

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
        if config.xy_geometry not in ("box", "radial_disk"):
            raise ValueError(
                f"xy_geometry must be 'box' or 'radial_disk', got {config.xy_geometry!r}"
            )
        if config.xy_geometry == "radial_disk" and self.cont_dim < 2:
            raise ValueError("xy_geometry='radial_disk' requires cont_dim >= 2")
        self.xy_geometry: str = str(config.xy_geometry)

        # MASAC keeps exact TanhNormal box density (project_xy=False to preserve Jacobian)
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

        self.register_buffer('_learned_cont_mask',torch.tensor(
            self.adapter.learned_cont_mask,dtype=torch.float32,device=self.device),persistent=False)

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

        self.actor = _MASACActor(
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            hidden_dims=config.hidden_dims,
            share_actor=self.share_actor,
            use_layer_norm=bool(config.use_layer_norm),
            small_head_init=bool(config.small_head_init),
        )
        self.critic = _TwinCentralizedCritic(
            num_agents=self.num_agents,
            q_in_dim=self.q_in_dim,
            hidden_dims=config.hidden_dims,
            share_critic=self.share_critic,
            use_layer_norm=bool(config.use_layer_norm),
        )
        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)

        # Temperature parameters (shared scalar (1,) or per-agent (N,))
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

        self.to(device=self.device, dtype=torch.float32)

        self.actor_opt = ZeroDriftMaskedAdamFP32(
            self.actor.parameters(),lr=float(config.actor_lr),
            num_agents=(0 if self.share_actor else self.num_agents))
        self.critic_opt = ZeroDriftMaskedAdamFP32(
            self.critic.parameters(),lr=float(config.critic_lr),
            num_agents=(0 if self.share_critic else self.num_agents))

        self._actor_params = tuple(self.actor.parameters())
        self._critic_params = tuple(self.critic.parameters())
        self._target_critic_params = tuple(self.target_critic.parameters())

        self.register_buffer(
            "_agent_mask_eye",
            torch.eye(self.num_agents, dtype=torch.bool, device=self.device),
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
        if self.obs_norm is not None:
            return self.obs_norm.normalize(obs)
        return obs

    @torch.no_grad()
    def _actor_cont_head_norm(self) -> torch.Tensor:
        """Mean Cauchy-Schwarz row norm (||w_k||_2 + |b_k|) of continuous mean head."""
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

    def _sample_policy(
        self,
        obs: torch.Tensor,
        alive: torch.Tensor,
        *,
        raw_obs: Optional[torch.Tensor] = None,
        valid_disc_mask: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_pre_tanh: bool = False,
    ) -> Tuple[Optional[torch.Tensor], ...]:
        """Single actor forward pass returning sampled actions and exact masked log-probs.

        Returns:
            ``(act_cont, log_pi_c, disc_oh, disc_idx, log_pi_d, valid_disc)`` (plus
            ``pre_tanh_u`` when ``return_pre_tanh=True``), where
            ``log_pi_d = -H_d = sum_k valid_k * p_k * log(p_k)`` (exact Rao-Blackwellized
            discrete log-prob / negative Shannon entropy, zero on dead agents).
        """
        mask_obs = obs if raw_obs is None else raw_obs
        mean, log_std, disc_logits = self.actor(obs)
        std = torch.exp(log_std)

        if deterministic:
            u = mean
        else:
            u = mean + std * torch.randn_like(mean)

        log_prob_u = -0.5 * (((u - mean) / std).square() + 2.0 * log_std + _LOG_2PI)
        if self.xy_geometry == "radial_disk":
            a_xy, log_det_xy = radial_tanh_squash_and_log_det(u[..., :2])
            log_pi_xy = (log_prob_u[..., :2] * self._learned_cont_mask[:2]).sum(dim=-1) - log_det_xy
            if self.cont_dim > 2:
                u_rest = u[..., 2:]
                a_rest = torch.tanh(u_rest)
                log_det_rest = 2.0 * (_LOG_2 - u_rest - F.softplus(-2.0 * u_rest))
                log_pi_rest = (
                    (log_prob_u[..., 2:] - log_det_rest) * self._learned_cont_mask[2:]
                ).sum(dim=-1)
                raw_cont = torch.cat([a_xy, a_rest], dim=-1)
                log_pi_c = log_pi_xy + log_pi_rest
            else:
                raw_cont = a_xy
                log_pi_c = log_pi_xy
        else:
            raw_cont = torch.tanh(u)
            # Exact numerically stable TanhNormal log-density (no disk-projection distortion)
            log_det = 2.0 * (_LOG_2 - u - F.softplus(-2.0 * u))
            log_pi_c = ((log_prob_u - log_det) * self._learned_cont_mask).sum(dim=-1)
        log_pi_c = torch.where(alive, log_pi_c, torch.zeros_like(log_pi_c))

        act_cont = self.adapter.apply_continuous(raw_cont, alive)

        if self.disc_dim == 0:
            if return_pre_tanh:
                return act_cont, log_pi_c, None, None, None, None, u
            return act_cont, log_pi_c, None, None, None, None

        assert disc_logits is not None
        valid_disc = self.adapter.get_valid_disc_mask(mask_obs, alive, valid_disc_mask)
        masked_logits = disc_logits.masked_fill(~valid_disc, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        probs = log_probs.exp().masked_fill(~valid_disc, 0.0)

        # Safe exact discrete log-prob (= -H_d) with zero gradient leak on masked slots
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
        obs_f32 = obs.to(device=self.device, dtype=torch.float32)
        alive = self.adapter.get_alive_mask(obs_f32, alive_mask)
        obs_norm = self._norm_obs(obs_f32)
        act_cont, _, _, disc_idx, _, _ = self._sample_policy(
            obs_norm,
            alive,
            raw_obs=obs_f32,
            valid_disc_mask=valid_disc_mask,
            deterministic=not explore,
        )
        if disc_idx is None:
            return act_cont, None
        return act_cont, disc_idx.to(dtype=torch.uint8)

    def _alpha_c_broadcast(self) -> torch.Tensor:
        return torch.exp(self.log_alpha_c).view(1, -1)  # (1, 1) or (1, N)

    def _alpha_d_broadcast(self) -> torch.Tensor:
        assert self.log_alpha_d is not None
        return torch.exp(self.log_alpha_d).view(1, -1)  # (1, 1) or (1, N)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Perform one strict-FP32, zero-sync MASAC update step.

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
        reward_eff = self.rew_norm.scale(reward) if self.rew_norm is not None else reward

        if self.disc_dim > 0:
            act_disc_idx = batch["act_disc"].to(dtype=torch.int64)
            act_disc_oh = F.one_hot(act_disc_idx, self.disc_dim).to(dtype=torch.float32)
        else:
            act_disc_oh = None

        state = self._build_state(obs_norm, priv)
        next_state = self._build_state(next_obs_norm, next_priv)
        replay_joint_act = self._pack_joint_action(act_cont, act_disc_oh)

        alpha_c = self._alpha_c_broadcast()
        alpha_d = self._alpha_d_broadcast() if self.disc_dim > 0 else None

        # ---- 1. Critic Update ----
        with torch.no_grad():
            next_cont, next_log_pi_c, next_oh, _, next_log_pi_d, _ = self._sample_policy(
                next_obs_norm,
                next_alive,
                raw_obs=next_obs,
                valid_disc_mask=batch.get("next_valid_disc_mask", None),
                deterministic=False,
            )
            next_joint_act = self._pack_joint_action(next_cont, next_oh)
            next_q_in = torch.cat([next_state, next_joint_act], dim=-1)
            tq1, tq2 = self.target_critic(next_q_in)
            target_q = torch.minimum(tq1, tq2)

            # Joint team entropy sum over all alive agents: sum_j m'_j (a_c log_pi_c + a_d log_pi_d)
            next_ent_term = alpha_c * next_log_pi_c
            if self.disc_dim > 0:
                assert alpha_d is not None and next_log_pi_d is not None
                next_ent_term = next_ent_term + alpha_d * next_log_pi_d
            team_next_ent = next_ent_term.sum(dim=-1)  # (B,)

            not_term = 1.0 - terminated
            if not self.share_critic:
                rew_t = reward_eff.unsqueeze(-1) if reward_eff.ndim == 1 else reward_eff
                not_term_t = not_term.unsqueeze(-1)
                ent_t = team_next_ent.unsqueeze(-1)
            else:
                rew_t = reward_eff.mean(dim=-1) if reward_eff.ndim == 2 else reward_eff
                not_term_t = not_term
                ent_t = team_next_ent

            y = rew_t + float(self.cfg.gamma) * not_term_t * (target_q - ent_t)

        q_in = torch.cat([state, replay_joint_act], dim=-1)
        q1, q2 = self.critic(q_in)

        w = (valid_world if self.share_critic else valid_agent).to(torch.float32)
        err1 = (q1 - y).square()
        err2 = (q2 - y).square()
        if self.share_critic:
            critic_loss = ((w * err1).sum() + (w * err2).sum()) / w.sum().clamp_min(1.0)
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

        actor_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        ent_c_mean = torch.zeros((), dtype=torch.float32, device=self.device)
        ent_d_mean = torch.zeros((), dtype=torch.float32, device=self.device)
        alpha_d_mean = (
            torch.exp(self.log_alpha_d).mean()
            if self.disc_dim > 0 and self.log_alpha_d is not None
            else torch.zeros((), dtype=torch.float32, device=self.device)
        )
        actor_diagnostics_count = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_sat95 = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_sat99 = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_tanh_grad_mean = torch.zeros((), dtype=torch.float32, device=self.device)

        do_actor_update = (self.update_steps + 1) > int(self.cfg.critic_warmup_updates)

        # ---- 2. Actor Update (single actor forward, frozen critic in try...finally) ----
        if do_actor_update:
            self.critic.requires_grad_(False)
            try:
                pi_cont, log_pi_c, pi_oh, _, log_pi_d, valid_disc, pre_tanh_u = self._sample_policy(
                    obs_norm,
                    alive,
                    raw_obs=obs,
                    valid_disc_mask=batch.get("valid_disc_mask", None),
                    deterministic=False,
                    return_pre_tanh=True,
                )

                per_agent_ent = alpha_c * log_pi_c
                if self.disc_dim > 0:
                    assert alpha_d is not None and log_pi_d is not None
                    per_agent_ent = per_agent_ent + alpha_d * log_pi_d

                if self.share_actor and self.share_critic:
                    pi_joint = self._pack_joint_action(pi_cont, pi_oh)
                    q1_pi, q2_pi = self.critic(torch.cat([state, pi_joint], dim=-1))
                    q_pi = torch.minimum(q1_pi, q2_pi)
                    team_alive = alive.any(dim=-1).to(dtype=torch.float32)
                    if valid_sample is not None:
                        team_alive = team_alive * valid_sample.to(dtype=torch.float32)
                    actor_loss = (
                        (per_agent_ent.sum(dim=-1) - q_pi) * team_alive
                    ).sum() / team_alive.sum().clamp_min(1.0)
                else:
                    # Independent / non-shared MASAC: teammates use CURRENT policy actions
                    # (detached), NEVER stale replay actions (Track 2 T2-31).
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
                        q1_cf, q2_cf = self.critic(cf_q_in.reshape(self.num_agents * bsz, -1))
                        q_cf = torch.minimum(q1_cf, q2_cf).reshape(self.num_agents, bsz).transpose(0, 1)
                    else:
                        q1_cf, q2_cf = self.critic(cf_q_in)
                        q_cf = torch.minimum(q1_cf, q2_cf)  # (B, N)

                    m = alive.to(dtype=torch.float32)
                    if valid_sample is not None:
                        m = m * valid_sample.to(dtype=torch.float32).unsqueeze(-1)
                    per_agent_loss = (
                        (per_agent_ent - q_cf) * m
                    ).sum(dim=0) / m.sum(dim=0).clamp_min(1.0)
                    actor_loss = per_agent_loss.mean()

                with torch.no_grad():
                    sat_mask = (
                        valid_agent.to(dtype=torch.float32).unsqueeze(-1)
                        * self._learned_cont_mask.view(1, 1, -1)
                    )
                    actor_diagnostics_count = sat_mask.sum()
                    sat_denom = actor_diagnostics_count.clamp_min(1.0)
                    abs_u = pre_tanh_u.detach().abs()
                    actor_sat95 = (
                        ((abs_u > 1.8317808).to(dtype=torch.float32) * sat_mask).sum()
                        / sat_denom
                    )
                    actor_sat99 = (
                        ((abs_u > 2.6466524).to(dtype=torch.float32) * sat_mask).sum()
                        / sat_denom
                    )
                    actor_tanh_grad_mean = (
                        ((1.0 - torch.tanh(pre_tanh_u.detach()).square()) * sat_mask).sum()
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
                actor_mask = (actor_valid.any(dim=0) if not self.share_actor else actor_valid.any())
                self.actor_opt.step(actor_mask)
            finally:
                self.critic.requires_grad_(True)

            # ---- 3. Branchless FP32 Masked Adam Temperature Updates ----
            with torch.no_grad():
                alive_f = alive.to(dtype=torch.float32)
                if valid_sample is not None:
                    alive_f = alive_f * valid_sample.to(dtype=torch.float32).unsqueeze(-1)

                # Continuous alpha: L = -log_alpha_c * (log_pi_c + target_entropy_c)
                # dL/d(log_alpha_c) = -(log_pi_c + target_entropy_c)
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

                # Discrete alpha: strictly masked to multi-option states (valid_count > 1)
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
                    # L = log_alpha_d * (H_d - target_H_d) => dL/d(log_alpha_d) = H_d - target_H_d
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

        # ---- 4. Polyak EMA Target Critic Update ----
        _foreach_polyak_update(self._target_critic_params,self._critic_params,
                               self.cfg.tau,active=critic_mask)
        self.update_steps += 1

        return {
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "q1_mean": q1.detach().mean(),
            "q2_mean": q2.detach().mean(),
            "target_q_mean": y.detach().mean(),
            "alpha_c": torch.exp(self.log_alpha_c).detach().mean(),
            "alpha_d": alpha_d_mean.detach(),
            "entropy_c": ent_c_mean.detach(),
            "entropy_d": ent_d_mean.detach(),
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
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def save(self, path: Union[str, Path]) -> None:
        """Save model, optimizers, masked Adam states, normalizers, config, and update counter."""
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
