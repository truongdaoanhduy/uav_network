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
  ``torch._foreach_*`` Polyak EMA, ``Adam(..., fused=is_cuda)``, zero ``.item()`` in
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
from baselines_clean.learner_diagnostics_v420 import critic_diagnostics,policy_diagnostics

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

LOG_STD_MIN: float = -5.0
LOG_STD_MAX: float = 2.0
_LOG_2: float = math.log(2.0)
_LOG_2PI: float = math.log(2.0 * math.pi)


def radial_tanh_squash_and_log_det(
    u_xy: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact bijective 2D radial-tanh map R^2 -> B_2(0, 1) and FP32-safe log|det J(u)|."""
    r2 = (u_xy * u_xy).sum(dim=-1, keepdim=True)
    small = r2 <= 1e-4  # r <= 1e-2; O(r^6) remainder ~1e-12 << FP32 eps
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
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.cont_dim = int(cont_dim)
        self.disc_dim = int(disc_dim)
        self.share_actor = bool(share_actor)
        out_dim = 2 * self.cont_dim + self.disc_dim

        if self.share_actor:
            self.mlp: nn.Module = _SharedMLP(obs_dim + num_agents, hidden_dims, out_dim)
            self.register_buffer("_agent_eye", torch.eye(num_agents, dtype=torch.float32))
        else:
            self.mlp = _BatchedEnsembleMLP(num_agents, obs_dim, hidden_dims, out_dim)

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
    motion_dim: int = 2
    alive_obs_idx: Optional[int] = 9
    power_cap_w: float = 0.1
    p_min_w: float = 0.025
    p_max_w: float = 0.1
    silent_idx: int = 0
    fixed_rf_power_w: Optional[Tuple[Optional[float], ...]] = None
    xy_geometry: str = "box"



class MASACUpdateMixinV414:
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Perform one strict-FP32, zero-sync MASAC update step.

        Returns a dict of detached 0-D GPU scalar tensors (zero ``.item()`` syncs).
        """
        obs = batch["obs"].to(dtype=torch.float32)
        next_obs = batch["next_obs"].to(dtype=torch.float32)
        act_cont = batch["act_cont"].to(dtype=torch.float32)
        bsz = obs.shape[0]
        reward = batch["reward"].to(dtype=torch.float32)
        terminated = batch["terminated"].to(dtype=torch.float32).reshape(bsz)
        valid_sample = batch.get("valid_mask", None)
        if valid_sample is not None:
            valid_sample = valid_sample.reshape(bsz)
        priv = batch.get("privileged", None)
        next_priv = batch.get("next_privileged", None)
        alive = self.adapter.get_alive_mask(obs, batch.get("alive_mask", None))
        next_alive = self.adapter.get_alive_mask(next_obs, batch.get("next_alive_mask", None))
        # A replay time-row may be valid while every UAV in it is retired.
        # Independent CTDE critics must freeze only their own dead slices.
        valid_agent = alive & (valid_sample.to(torch.bool).unsqueeze(-1)
                               if valid_sample is not None else torch.ones_like(alive))
        valid_world = valid_agent.any(dim=-1)
        critic_mask = valid_world.any() if self.share_critic else valid_agent.any(dim=0)


        if self.disc_dim > 0:
            act_disc_idx = batch["act_disc"].to(dtype=torch.int64)
            act_disc_oh = F.one_hot(act_disc_idx, self.disc_dim).to(dtype=torch.float32)
        else:
            act_disc_oh = None

        state = self._build_state(obs, priv)
        next_state = self._build_state(next_obs, next_priv)
        replay_joint_act = self._pack_joint_action(act_cont, act_disc_oh)

        alpha_c = self._alpha_c_broadcast()
        alpha_d = self._alpha_d_broadcast() if self.disc_dim > 0 else None

        # ---- 1. Critic Update ----
        with torch.no_grad():
            next_cont, next_log_pi_c, next_oh, _, next_log_pi_d, _ = self._sample_policy(
                next_obs,
                next_alive,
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
                rew_t = reward.unsqueeze(-1) if reward.ndim == 1 else reward
                not_term_t = not_term.unsqueeze(-1)
                ent_t = team_next_ent.unsqueeze(-1)
            else:
                rew_t = reward.mean(dim=-1) if reward.ndim == 2 else reward
                not_term_t = not_term
                ent_t = team_next_ent

            y = rew_t + float(self.cfg.gamma) * not_term_t * (target_q - ent_t)

        q_in = torch.cat([state, replay_joint_act], dim=-1)
        q1, q2 = self.critic(q_in)

        w = (valid_world if self.share_critic else valid_agent).to(torch.float32)
        errors = w * ((q1 - y).square() + (q2 - y).square())
        critic_loss = (errors.sum() / w.sum().clamp_min(1.0) if self.share_critic
                       else (errors.sum(dim=0) / w.sum(dim=0).clamp_min(1.0)).sum())

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_norm = _clip_grad_norm_batched_or_global(
            self._critic_params,
            self.cfg.grad_clip_norm,
            per_agent_dim0=not self.share_critic,
            num_agents=self.num_agents,
        )
        self.critic_opt.step(critic_mask)

        # ---- 2. Actor Update (single actor forward, frozen critic in try...finally) ----
        self.critic.requires_grad_(False)
        try:
            pi_cont, log_pi_c, pi_oh, _, log_pi_d, valid_disc = self._sample_policy(
                obs,
                alive,
                valid_disc_mask=batch.get("valid_disc_mask", None),
                deterministic=False,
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
                actor_loss = per_agent_loss.mean() if self.share_actor else per_agent_loss.sum()

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_norm = _clip_grad_norm_batched_or_global(
                self._actor_params,
                self.cfg.grad_clip_norm,
                per_agent_dim0=not self.share_actor,
                num_agents=self.num_agents,
            )
            actor_valid=alive
            if valid_sample is not None:
                actor_valid=actor_valid & valid_sample.to(dtype=torch.bool).unsqueeze(-1)
            actor_mask=(actor_valid.any(dim=0) if not self.share_actor else actor_valid.any())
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
            else:
                ent_d_mean = torch.zeros((), dtype=torch.float32, device=self.device)
                alpha_d_mean = torch.zeros((), dtype=torch.float32, device=self.device)

        # ---- 4. Polyak EMA Target Critic Update ----
        _foreach_polyak_update(self._target_critic_params,self._critic_params,
                               self.cfg.tau,active=critic_mask)
        self.update_steps += 1

        return {
            **critic_diagnostics(q1,q2,y,w,critic_norm),
            **policy_diagnostics(self._last_raw_cont_diagnostic,pi_cont.detach(),actor_valid,
                actor_norm,pi_oh.detach().argmax(-1) if pi_oh is not None else None,
                p_min_w=self.cfg.p_min_w,p_max_w=self.cfg.p_max_w),
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "alpha_c": torch.exp(self.log_alpha_c).detach().mean(),
            "alpha_d": alpha_d_mean.detach(),
            "entropy_c": ent_c_mean.detach(),
            "entropy_d": ent_d_mean.detach(),
        }


__all__=[k for k in globals() if not k.startswith('__')]
