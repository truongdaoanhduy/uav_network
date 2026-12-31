"""Canonical strict-FP32, zero-sync MADDPG baseline (BenchMARL parity with MATD3V424).

Minimal fair delta from MATD3V424:
- Single centralized Q-critic Q(s, a) (no twin Q2 / clipped double-Q).
- policy_delay = 1 (actor & targets update every critic step).
- target_policy_noise = 0.0, noise_clip = 0.0 (no TD3 target smoothing).
- Shared backbone [256, 256] + MaskedBatchNorm1dV421, box_tanh XY mapping,
  pre_tanh_reg = 0.001, reward_scale = 0.001, tau = 0.01, grad_clip_norm = 10.0.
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

from baselines_clean.checkpoint_v423 import load_checkpoint_v423
from baselines_clean.hidden_norm_v421 import (
    KINDS,
    batchnorm_inference,
    batchnorm_sample_mask,
    copy_running_stats,
    normalized_copy,
)
from baselines_clean.learner_diagnostics_v420 import critic_diagnostics, policy_diagnostics
from baselines_clean.pre_tanh_regularization_v420 import masked_pre_tanh_penalty, pre_tanh_xy_statistics
from baselines_clean.matd3_components_v414 import (
    Neighbor82ActionAdapter,
    _BatchedEnsembleMLP,
    _MATD3Actor,
    _SharedMLP,
    _clip_grad_norm_batched_or_global,
    _foreach_polyak_update,
    masked_st_gumbel_softmax,
)
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32


@dataclass
class MADDPGConfigV426:
    """Configuration for ``MADDPGV426`` (BenchMARL MADDPG + V424 contract)."""

    num_agents: int = 6
    obs_dim: int = 91
    cont_dim: int = 5
    disc_dim: int = 8
    privileged_dim: int = 0
    hidden_dims: Tuple[int, ...] = (256, 256)
    share_param: bool = True
    share_actor: Optional[bool] = None
    share_critic: Optional[bool] = None
    gamma: float = 0.99
    tau: float = 0.01
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    policy_delay: int = 1
    target_policy_noise: float = 0.0
    noise_clip: float = 0.0
    expl_noise: float = 0.1
    gumbel_tau: float = 1.0
    grad_clip_norm: float = 10.0
    pre_tanh_reg: float = 0.001
    reward_scale: float = 0.001
    motion_dim: int = 2
    alive_obs_idx: Optional[int] = 9
    project_xy: bool = False
    xy_geometry: str = "box"
    xy_mapping_v424: str = "box_tanh"
    power_cap_w: float = 0.1
    p_min_w: float = 0.025
    p_max_w: float = 0.1
    silent_idx: int = 0
    fixed_rf_power_w: Optional[Tuple[Optional[float], ...]] = None
    hidden_norm: str = "batchnorm"
    experiment_version: str = "V424_HARD_BOUNDARY_ZHANG_MAX_1"


class _SingleCentralizedCritic(nn.Module):
    """Single centralized Q-critic Q(s, a) with BatchNorm-safe policy eval."""

    def __init__(
        self,
        *,
        num_agents: int,
        q_in_dim: int,
        hidden_dims: Sequence[int],
        share_critic: bool,
        hidden_norm: str = "none",
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.q_in_dim = int(q_in_dim)
        self.share_critic = bool(share_critic)
        if self.share_critic:
            base: nn.Module = _SharedMLP(q_in_dim, hidden_dims, 1)
            self.q1: nn.Module = normalized_copy(base, hidden_norm) if hidden_norm != "none" else base
        else:
            if hidden_norm != "none":
                raise ValueError("MADDPG hidden_norm currently requires share_critic=True")
            self.q1 = _BatchedEnsembleMLP(num_agents, q_in_dim, hidden_dims, 1)

    def forward(self, q_in: torch.Tensor) -> torch.Tensor:
        if self.share_critic:
            return self.q1(q_in).squeeze(-1)
        x = q_in.unsqueeze(0).expand(self.num_agents, -1, -1).contiguous() if q_in.ndim == 2 else q_in
        return self.q1(x).squeeze(-1).transpose(0, 1)

    def q1_forward(self, q_in: torch.Tensor) -> torch.Tensor:
        # Policy-gradient evaluation must not mutate critic BatchNorm statistics.
        with batchnorm_inference(self.q1):
            return self.forward(q_in)


class MADDPGV426(nn.Module):
    """Canonical strict-FP32, zero-sync MADDPG learner matching V424 contract."""

    _is_deterministic_actor: bool = True

    def __init__(
        self,
        config: Optional[MADDPGConfigV426] = None,
        *,
        device: Union[str, torch.device] = "cpu",
        **kwargs,
    ) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("Pass config or keyword fields, not both")
        cfg = config or MADDPGConfigV426(**kwargs)
        if cfg.hidden_norm not in KINDS:
            raise ValueError(f"Unsupported hidden_norm: {cfg.hidden_norm!r}")
        if cfg.xy_mapping_v424 != "box_tanh" or cfg.xy_geometry != "box":
            raise ValueError("Only box_tanh XY mapping is supported")
        if cfg.project_xy:
            raise ValueError("V424 box_tanh requires project_xy=False")
        if cfg.policy_delay != 1:
            raise ValueError(f"Canonical MADDPG requires policy_delay=1, got {cfg.policy_delay}")
        if cfg.target_policy_noise != 0.0 or cfg.noise_clip != 0.0:
            raise ValueError("Canonical MADDPG requires target_policy_noise=0.0 and noise_clip=0.0")
        if isinstance(cfg.reward_scale, bool) or not math.isfinite(float(cfg.reward_scale)) or float(cfg.reward_scale) <= 0.0:
            raise ValueError(f"MADDPG reward_scale must be finite and > 0, got {cfg.reward_scale}")
        if isinstance(cfg.pre_tanh_reg, bool) or not math.isfinite(float(cfg.pre_tanh_reg)) or float(cfg.pre_tanh_reg) < 0.0:
            raise ValueError(f"MADDPG pre_tanh_reg must be finite and >= 0, got {cfg.pre_tanh_reg}")

        self.cfg = cfg
        self.device = torch.device(device)
        self.num_agents = int(cfg.num_agents)
        self.obs_dim = int(cfg.obs_dim)
        self.cont_dim = int(cfg.cont_dim)
        self.disc_dim = int(cfg.disc_dim)
        self.privileged_dim = int(cfg.privileged_dim)
        self.xy_geometry = cfg.xy_geometry
        self.share_actor = cfg.share_param if cfg.share_actor is None else bool(cfg.share_actor)
        self.share_critic = cfg.share_param if cfg.share_critic is None else bool(cfg.share_critic)
        if cfg.hidden_norm != "none" and (not self.share_actor or not self.share_critic):
            raise ValueError("MADDPG hidden_norm requires shared actor/critic")

        self.adapter = Neighbor82ActionAdapter(
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            motion_dim=cfg.motion_dim,
            alive_obs_idx=cfg.alive_obs_idx,
            project_xy=cfg.project_xy,
            power_cap_w=cfg.power_cap_w,
            p_min_w=cfg.p_min_w,
            p_max_w=cfg.p_max_w,
            silent_idx=cfg.silent_idx,
            fixed_rf_power_w=cfg.fixed_rf_power_w,
        )

        self.actor = _MATD3Actor(
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            hidden_dims=cfg.hidden_dims,
            share_actor=self.share_actor,
        )
        if cfg.hidden_norm != "none":
            self.actor.mlp = normalized_copy(self.actor.mlp, cfg.hidden_norm)

        state_dim = self.num_agents * self.obs_dim + self.privileged_dim
        joint_act_dim = self.num_agents * (self.cont_dim + self.disc_dim)
        self.critic = _SingleCentralizedCritic(
            num_agents=self.num_agents,
            q_in_dim=state_dim + joint_act_dim,
            hidden_dims=cfg.hidden_dims,
            share_critic=self.share_critic,
            hidden_norm=cfg.hidden_norm,
        )
        self.target_actor = copy.deepcopy(self.actor).requires_grad_(False)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.register_buffer("_agent_mask_eye", torch.eye(self.num_agents, dtype=torch.bool))
        self.register_buffer(
            "_learned_cont_mask",
            torch.tensor(self.adapter.learned_cont_mask, dtype=torch.float32),
            persistent=False,
        )
        self.to(self.device)
        self.target_actor.eval()
        self.target_critic.eval()

        self._actor_params = tuple(self.actor.parameters())
        self._critic_params = tuple(self.critic.parameters())
        self._target_actor_params = tuple(self.target_actor.parameters())
        self._target_critic_params = tuple(self.target_critic.parameters())
        self.actor_opt = ZeroDriftMaskedAdamFP32(
            self._actor_params, lr=cfg.actor_lr, num_agents=0 if self.share_actor else self.num_agents
        )
        self.critic_opt = ZeroDriftMaskedAdamFP32(
            self._critic_params, lr=cfg.critic_lr, num_agents=0 if self.share_critic else self.num_agents
        )
        self.update_steps: int = 0

    def train(self, mode: bool = True) -> "MADDPGV426":
        super().train(mode)
        self.target_actor.eval()
        self.target_critic.eval()
        return self

    def _build_state(self, obs: torch.Tensor, privileged: Optional[torch.Tensor]) -> torch.Tensor:
        flat = obs.reshape(obs.shape[0], self.num_agents * self.obs_dim)
        if self.privileged_dim > 0:
            if privileged is None:
                raise ValueError("privileged tensor required when privileged_dim > 0")
            return torch.cat([flat, privileged.to(dtype=torch.float32)], dim=-1)
        return flat

    def _pack_joint_action(self, act_cont: torch.Tensor, act_disc_oh: Optional[torch.Tensor]) -> torch.Tensor:
        if self.disc_dim > 0:
            assert act_disc_oh is not None
            return torch.cat([act_cont, act_disc_oh], dim=-1).reshape(act_cont.shape[0], -1)
        return act_cont.reshape(act_cont.shape[0], -1)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        *,
        explore: bool = False,
        alive_mask: Optional[torch.Tensor] = None,
        valid_disc_mask: Optional[torch.Tensor] = None,
        noise_scale: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        with batchnorm_inference(self.actor):
            obs_f32 = obs.to(device=self.device, dtype=torch.float32)
            alive = self.adapter.get_alive_mask(obs_f32, alive_mask)
            raw_cont, disc_logits = self.actor(obs_f32)
            if explore:
                sigma = self.cfg.expl_noise if noise_scale is None else float(noise_scale)
                if sigma > 0.0:
                    raw_cont = (raw_cont + torch.randn_like(raw_cont) * sigma).clamp(-1.0, 1.0)
            act_cont = self.adapter.apply_continuous(raw_cont, alive)
            if self.disc_dim > 0:
                assert disc_logits is not None
                valid_disc = self.adapter.get_valid_disc_mask(obs_f32, alive, valid_disc_mask)
                disc_oh, disc_idx = masked_st_gumbel_softmax(
                    disc_logits, valid_disc, tau=self.cfg.gumbel_tau, add_gumbel_noise=explore
                )
                _, act_disc = self.adapter.apply_discrete_dead_mask(disc_oh, disc_idx, alive)
                act_disc = act_disc.to(dtype=torch.uint8)
            else:
                act_disc = None
            return act_cont, act_disc

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        obs = batch["obs"].to(dtype=torch.float32)
        next_obs = batch["next_obs"].to(dtype=torch.float32)
        act_cont = batch["act_cont"].to(dtype=torch.float32)
        bsz = obs.shape[0]
        reward = batch["reward"].to(dtype=torch.float32) * float(self.cfg.reward_scale)
        terminated = batch["terminated"].to(dtype=torch.float32).reshape(bsz)
        valid_sample = batch.get("valid_mask")
        if valid_sample is not None:
            valid_sample = valid_sample.reshape(bsz)
        alive = self.adapter.get_alive_mask(obs, batch.get("alive_mask"))
        next_alive = self.adapter.get_alive_mask(next_obs, batch.get("next_alive_mask"))
        valid_agent = alive & (
            valid_sample.to(torch.bool).unsqueeze(-1) if valid_sample is not None else torch.ones_like(alive)
        )
        valid_world = valid_agent.any(dim=-1)
        critic_mask = valid_world.any() if self.share_critic else valid_agent.any(dim=0)
        actor_mask = valid_agent.any() if self.share_actor else valid_agent.any(dim=0)

        with batchnorm_sample_mask(self.actor, valid_agent.reshape(-1)), \
             batchnorm_sample_mask(self.critic, valid_world):
            act_disc_oh = (
                F.one_hot(batch["act_disc"].to(dtype=torch.int64), self.disc_dim).to(dtype=torch.float32)
                if self.disc_dim > 0 else None
            )
            state = self._build_state(obs, batch.get("privileged"))
            next_state = self._build_state(next_obs, batch.get("next_privileged"))
            replay_joint_act = self._pack_joint_action(act_cont, act_disc_oh)

            # 1. Single-Critic Bellman Target (no target smoothing, no twin min)
            with torch.no_grad():
                next_raw_cont, next_disc_logits = self.target_actor(next_obs)
                next_act_cont = self.adapter.apply_continuous(next_raw_cont, next_alive)
                if self.disc_dim > 0:
                    assert next_disc_logits is not None
                    n_valid = self.adapter.get_valid_disc_mask(next_obs, next_alive, batch.get("next_valid_disc_mask"))
                    n_oh, n_idx = masked_st_gumbel_softmax(next_disc_logits, n_valid, tau=1.0, add_gumbel_noise=False)
                    next_disc_oh, _ = self.adapter.apply_discrete_dead_mask(n_oh, n_idx, next_alive)
                else:
                    next_disc_oh = None
                next_q_in = torch.cat([next_state, self._pack_joint_action(next_act_cont, next_disc_oh)], dim=-1)
                target_q = self.target_critic(next_q_in)
                not_term = 1.0 - terminated
                if not self.share_critic:
                    rew_t = reward.unsqueeze(-1) if reward.ndim == 1 else reward
                    not_term_t = not_term.unsqueeze(-1)
                else:
                    rew_t = reward.mean(dim=-1) if reward.ndim == 2 else reward
                    not_term_t = not_term
                y = rew_t + float(self.cfg.gamma) * not_term_t * target_q

            q1 = self.critic(torch.cat([state, replay_joint_act], dim=-1))
            w = (valid_world if self.share_critic else valid_agent).to(torch.float32)
            critic_loss = (
                (w * (q1 - y).square()).sum() / w.sum().clamp_min(1.0)
                if self.share_critic
                else ((w * (q1 - y).square()).sum(dim=0) / w.sum(dim=0).clamp_min(1.0)).sum()
            )
            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            critic_norm = _clip_grad_norm_batched_or_global(
                self._critic_params, self.cfg.grad_clip_norm,
                per_agent_dim0=not self.share_critic, num_agents=self.num_agents,
            )
            self.critic_opt.step(critic_mask)

            # 2. Actor Update (every step: policy_delay == 1)
            self.critic.requires_grad_(False)
            try:
                raw_cont, disc_logits, pre_act = self.actor(obs, return_preactivation=True)
                pi_cont = self.adapter.apply_continuous(raw_cont, alive)
                if self.disc_dim > 0:
                    assert disc_logits is not None
                    v_disc = self.adapter.get_valid_disc_mask(obs, alive, batch.get("valid_disc_mask"))
                    pi_oh, pi_idx = masked_st_gumbel_softmax(disc_logits, v_disc, tau=self.cfg.gumbel_tau, add_gumbel_noise=True)
                    pi_disc_oh, pi_disc_idx = self.adapter.apply_discrete_dead_mask(pi_oh, pi_idx, alive)
                else:
                    pi_disc_oh, pi_disc_idx = None, None
                q_pi = self.critic.q1_forward(torch.cat([state, self._pack_joint_action(pi_cont, pi_disc_oh)], dim=-1))
                w_a = valid_world.to(torch.float32)
                actor_loss = -(q_pi * w_a).sum() / w_a.sum().clamp_min(1.0)
                pre_pen = masked_pre_tanh_penalty(
                    pre_act if float(self.cfg.pre_tanh_reg) > 0.0 else pre_act.detach(),
                    valid_agent, self._learned_cont_mask, share_actor=self.share_actor,
                )
                if float(self.cfg.pre_tanh_reg) > 0.0:
                    actor_loss = actor_loss + float(self.cfg.pre_tanh_reg) * pre_pen
                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_norm = _clip_grad_norm_batched_or_global(
                    self._actor_params, self.cfg.grad_clip_norm,
                    per_agent_dim0=not self.share_actor, num_agents=self.num_agents,
                )
                self.actor_opt.step(actor_mask)
            finally:
                self.critic.requires_grad_(True)

        # 3. Polyak EMA Target Updates (every step)
        _foreach_polyak_update(self._target_actor_params, self._actor_params, self.cfg.tau, active=actor_mask)
        _foreach_polyak_update(self._target_critic_params, self._critic_params, self.cfg.tau, active=critic_mask)
        if self.cfg.hidden_norm == "batchnorm":
            copy_running_stats(self.actor, self.target_actor, valid_agent.any(), tau=self.cfg.tau)
            copy_running_stats(self.critic, self.target_critic, valid_agent.any(), tau=self.cfg.tau)
        self.update_steps += 1

        return {
            **critic_diagnostics(q1, q1, y, w, critic_norm),
            **policy_diagnostics(
                raw_cont.detach(), pi_cont.detach(), valid_agent, actor_norm,
                pi_disc_idx.detach() if pi_disc_idx is not None else None,
                p_min_w=self.cfg.p_min_w, p_max_w=self.cfg.p_max_w,
            ),
            **pre_tanh_xy_statistics(pre_act.detach(), raw_cont.detach(), valid_agent),
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "actor_updated": torch.tensor(True, dtype=torch.bool, device=self.device),
        }

    def save(self, path: Union[str, Path]) -> None:
        from baselines_clean.unified_e2e_common_v414 import _atomic_torch_save
        payload = {
            "config": asdict(self.cfg),
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "update_steps": int(self.update_steps),
        }
        _atomic_torch_save(payload, Path(path))

    def load(self, path: Union[str, Path], *, load_optimizers: bool = True) -> dict:
        return load_checkpoint_v423(self, Path(path), load_optimizers=load_optimizers)


__all__ = ["MADDPGConfigV426", "MADDPGV426", "_SingleCentralizedCritic"]
