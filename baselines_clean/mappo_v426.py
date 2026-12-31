"""Canonical strict-FP32, zero-sync MAPPO baseline (BenchMARL + On-Policy PPO).

Architecture & fairness contract:
- Shared actor [256, 256] + LayerNorm (TanhNormal box_tanh + MaskedCategorical),
  returning (mean, log_std, disc_logits) for 100% compatibility with BatchedActors.
- Centralized state-value critic V(s) [256, 256] + LayerNorm (observations only,
  no actions, no target network).
- ValueNorm (PopArt/RMV running mean/std) for value target stability.
- Single-launch NVIDIA Warp FP32 GAE on CUDA (PyTorch fallback on CPU) with exact
  terminated vs truncated/stagger_mask bootstrap handling.
- ZeroDriftMaskedAdamFP32 for actor_opt & critic_opt (100% checkpoint_v423 parity).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines_clean.categorical_mask_v418 import masked_logits_v418
from baselines_clean.checkpoint_v423 import load_checkpoint_v423
from baselines_clean.gae_warp_v426 import compute_gae_v426
from baselines_clean.hidden_norm_v421 import KINDS, normalized_copy
from baselines_clean.masac_components_v414 import _LOG_2, _LOG_2PI, _MASACActor
from baselines_clean.matd3_components_v414 import (
    Neighbor82ActionAdapter,
    _SharedMLP,
    _clip_grad_norm_batched_or_global,
)
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32


@dataclass
class MAPPOConfigV426:
    """Configuration for ``MAPPOV426`` (BenchMARL MAPPO + V424 contract)."""

    num_agents: int = 6
    obs_dim: int = 91
    cont_dim: int = 5
    disc_dim: int = 8
    privileged_dim: int = 0
    hidden_dims: Tuple[int, ...] = (256, 256)
    share_param: bool = True
    hidden_norm: str = "layernorm"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    use_clipped_value_loss: bool = True
    use_huber_loss: bool = False
    huber_delta: float = 10.0
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    use_value_norm: bool = True
    normalize_advantage: bool = True
    rollout_steps: int = 128
    ppo_epochs: int = 8
    num_minibatches: int = 64
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    grad_clip_norm: float = 0.5
    reward_scale: float = 0.001
    tau: float = 0.01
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
    experiment_version: str = "V424_HARD_BOUNDARY_ZHANG_MAX_1"


class ValueNormFP32(nn.Module):
    """Zero-sync FP32 running mean/std normalizer for PPO value targets."""

    def __init__(self, beta: float = 0.999, epsilon: float = 1e-5) -> None:
        super().__init__()
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.register_buffer("running_mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("running_mean_sq", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("debiasing_term", torch.zeros(1, dtype=torch.float32))

    def _mean_std(self) -> Tuple[torch.Tensor, torch.Tensor]:
        debiased = self.debiasing_term.clamp_min(self.epsilon)
        mean = self.running_mean / debiased
        mean_sq = self.running_mean_sq / debiased
        var = (mean_sq - mean * mean).clamp_min(1e-6)
        active = self.debiasing_term >= self.epsilon
        eff_mean = torch.where(active, mean, torch.zeros_like(mean))
        eff_std = torch.where(active, var.sqrt(), torch.ones_like(var))
        return eff_mean, eff_std

    @torch.no_grad()
    def update(self, values: torch.Tensor, mask: Optional[torch.Tensor] = None) -> None:
        v = values.to(dtype=torch.float32)
        if mask is not None:
            m = mask.to(device=v.device, dtype=torch.float32)
            cnt = m.sum()
            has_valid = cnt > 0.0
            denom = cnt.clamp_min(1.0)
            batch_mean = (v * m).sum() / denom
            batch_sq = (v * v * m).sum() / denom
        else:
            has_valid = torch.tensor(v.numel() > 0, device=v.device)
            batch_mean = v.mean() if v.numel() > 0 else torch.zeros((), device=v.device)
            batch_sq = (v * v).mean() if v.numel() > 0 else torch.zeros((), device=v.device)
        new_mean = self.beta * self.running_mean + (1.0 - self.beta) * batch_mean
        new_sq = self.beta * self.running_mean_sq + (1.0 - self.beta) * batch_sq
        new_deb = self.beta * self.debiasing_term + (1.0 - self.beta)
        self.running_mean.copy_(torch.where(has_valid, new_mean, self.running_mean))
        self.running_mean_sq.copy_(torch.where(has_valid, new_sq, self.running_mean_sq))
        self.debiasing_term.copy_(torch.where(has_valid, new_deb, self.debiasing_term))

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        mean, std = self._mean_std()
        return (values.to(dtype=torch.float32) - mean) / std

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        mean, std = self._mean_std()
        return values.to(dtype=torch.float32) * std + mean


class _CentralizedValueCritic(nn.Module):
    """Centralized state-value critic V(s) (observations only, no actions)."""

    def __init__(self, state_dim: int, hidden_dims: Sequence[int], hidden_norm: str = "layernorm") -> None:
        super().__init__()
        base = _SharedMLP(state_dim, hidden_dims, 1)
        self.v_net: nn.Module = normalized_copy(base, hidden_norm) if hidden_norm != "none" else base

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.v_net(state).squeeze(-1)


class MAPPOV426(nn.Module):
    """Canonical strict-FP32, zero-sync MAPPO learner with Warp GPU GAE."""

    def __init__(
        self,
        config: Optional[MAPPOConfigV426] = None,
        *,
        device: Union[str, torch.device] = "cpu",
        **kwargs,
    ) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("Pass config or keyword fields, not both")
        cfg = config or MAPPOConfigV426(**kwargs)
        if cfg.hidden_norm not in KINDS:
            raise ValueError(f"Unsupported hidden_norm: {cfg.hidden_norm!r}")
        if cfg.hidden_norm == "batchnorm":
            raise ValueError("MAPPO forbids BatchNorm (causes on-policy train/eval ratio collapse); use layernorm")
        if cfg.xy_mapping_v424 != "box_tanh" or cfg.xy_geometry != "box":
            raise ValueError("Only box_tanh XY mapping is supported")
        if cfg.project_xy:
            raise ValueError("V424 box_tanh requires project_xy=False")
        if isinstance(cfg.reward_scale, bool) or not math.isfinite(float(cfg.reward_scale)) or float(cfg.reward_scale) <= 0.0:
            raise ValueError(f"MAPPO reward_scale must be finite and > 0, got {cfg.reward_scale}")
        if cfg.rollout_steps < 1 or cfg.ppo_epochs < 1 or cfg.num_minibatches < 1:
            raise ValueError("rollout_steps, ppo_epochs, and num_minibatches must be >= 1")

        self.cfg = cfg
        self.device = torch.device(device)
        self.num_agents = int(cfg.num_agents)
        self.obs_dim = int(cfg.obs_dim)
        self.cont_dim = int(cfg.cont_dim)
        self.disc_dim = int(cfg.disc_dim)
        self.privileged_dim = int(cfg.privileged_dim)
        self.xy_geometry = cfg.xy_geometry
        self.share_actor = True
        self.share_critic = True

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
        self.register_buffer(
            "_learned_cont_mask",
            torch.tensor(self.adapter.learned_cont_mask, dtype=torch.bool),
        )
        self._all_cont_learned: bool = bool(all(self.adapter.learned_cont_mask))

        self.actor = _MASACActor(
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            hidden_dims=cfg.hidden_dims,
            share_actor=True,
        )
        if cfg.hidden_norm != "none":
            self.actor.mlp = normalized_copy(self.actor.mlp, cfg.hidden_norm)

        state_dim = self.num_agents * self.obs_dim + self.privileged_dim
        self.critic = _CentralizedValueCritic(state_dim, cfg.hidden_dims, hidden_norm=cfg.hidden_norm)
        self.value_norm = ValueNormFP32() if cfg.use_value_norm else None
        self.to(self.device)

        self._actor_params = tuple(self.actor.parameters())
        self._critic_params = tuple(self.critic.parameters())
        self.actor_opt = ZeroDriftMaskedAdamFP32(self._actor_params, lr=cfg.actor_lr, num_agents=0)
        self.critic_opt = ZeroDriftMaskedAdamFP32(self._critic_params, lr=cfg.critic_lr, num_agents=0)
        self.update_steps: int = 0

    def _build_state(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.reshape(obs.shape[0], self.num_agents * self.obs_dim)

    def _tanh_normal_log_prob(
        self, u_cont: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        std = torch.exp(log_std)
        log_gauss = -0.5 * (((u_cont - mean) / std).square() + 2.0 * log_std + _LOG_2PI)
        log_det = 2.0 * (_LOG_2 - u_cont - F.softplus(-2.0 * u_cont))
        per_dim_lp = log_gauss - log_det
        per_dim_ent = log_std + 0.5 * (1.0 + _LOG_2PI)
        if not self._all_cont_learned:
            mask_f = self._learned_cont_mask.to(dtype=torch.float32)
            per_dim_lp = per_dim_lp * mask_f
            per_dim_ent = per_dim_ent * mask_f
        return per_dim_lp.sum(dim=-1), per_dim_ent.sum(dim=-1)

    @torch.no_grad()
    def evaluate_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return denormalized centralized value V(s) broadcast to (B, N)."""
        obs_f32 = obs.to(device=self.device, dtype=torch.float32)
        v_norm = self.critic(self._build_state(obs_f32))
        v = self.value_norm.denormalize(v_norm) if self.value_norm is not None else v_norm
        return v.unsqueeze(-1).expand(-1, self.num_agents).contiguous()

    @torch.no_grad()
    def act_with_info(
        self,
        obs: torch.Tensor,
        *,
        explore: bool = True,
        alive_mask: Optional[torch.Tensor] = None,
        valid_disc_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample hybrid action and return (act_cont, act_disc, u_cont, log_prob, value_denorm)."""
        obs_f32 = obs.to(device=self.device, dtype=torch.float32)
        alive = self.adapter.get_alive_mask(obs_f32, alive_mask)
        mean, log_std, disc_logits = self.actor(obs_f32)
        std = torch.exp(log_std)
        u_cont = (mean + std * torch.randn_like(mean)) if explore else mean
        act_cont = self.adapter.apply_continuous(torch.tanh(u_cont), alive)
        log_prob_c, _ = self._tanh_normal_log_prob(u_cont, mean, log_std)

        if self.disc_dim > 0:
            assert disc_logits is not None
            valid_disc = self.adapter.get_valid_disc_mask(obs_f32, alive, valid_disc_mask)
            masked_logits = masked_logits_v418(disc_logits.to(dtype=torch.float32), valid_disc)
            log_probs_d = F.log_softmax(masked_logits, dim=-1)
            if explore:
                u_g = torch.rand_like(disc_logits).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u_g))
                disc_idx = masked_logits_v418(disc_logits.to(dtype=torch.float32) + gumbel, valid_disc).argmax(dim=-1)
            else:
                disc_idx = masked_logits.argmax(dim=-1)
            disc_oh = F.one_hot(disc_idx, self.disc_dim).to(dtype=torch.float32)
            _, act_disc = self.adapter.apply_discrete_dead_mask(disc_oh, disc_idx, alive)
            log_prob_d = log_probs_d.gather(-1, act_disc.unsqueeze(-1)).squeeze(-1)
            act_disc = act_disc.to(dtype=torch.uint8)
            log_prob = torch.where(alive, log_prob_c + log_prob_d, torch.zeros_like(log_prob_c))
        else:
            act_disc = None
            log_prob = torch.where(alive, log_prob_c, torch.zeros_like(log_prob_c))

        values = self.evaluate_value(obs_f32)
        return act_cont, act_disc, u_cont, log_prob, values

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        *,
        explore: bool = False,
        alive_mask: Optional[torch.Tensor] = None,
        valid_disc_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Decentralized action inference (compatible with evaluate_vectorized & BatchedActors)."""
        act_cont, act_disc, _, _, _ = self.act_with_info(
            obs, explore=explore, alive_mask=alive_mask, valid_disc_mask=valid_disc_mask
        )
        return act_cont, act_disc

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        u_cont: torch.Tensor,
        act_disc: Optional[torch.Tensor],
        alive: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiably evaluate stored (u_cont, act_disc) for PPO ratio & entropy."""
        mean, log_std, disc_logits = self.actor(obs)
        log_prob_c, ent_c = self._tanh_normal_log_prob(u_cont, mean, log_std)
        if self.disc_dim > 0:
            assert disc_logits is not None and act_disc is not None
            valid_disc = self.adapter.get_valid_disc_mask(obs, alive)
            masked_logits = masked_logits_v418(disc_logits.to(dtype=torch.float32), valid_disc)
            log_probs_d = F.log_softmax(masked_logits, dim=-1)
            probs_d = F.softmax(masked_logits, dim=-1)
            safe_lp_d = torch.where(valid_disc, log_probs_d, torch.zeros_like(log_probs_d))
            log_prob_d = safe_lp_d.gather(-1, act_disc.to(dtype=torch.int64).unsqueeze(-1)).squeeze(-1)
            ent_d = -(probs_d * safe_lp_d).sum(dim=-1)
            log_prob = torch.where(alive, log_prob_c + log_prob_d, torch.zeros_like(log_prob_c))
        else:
            ent_d = torch.zeros_like(ent_c)
            log_prob = torch.where(alive, log_prob_c, torch.zeros_like(log_prob_c))
        v_norm = self.critic(self._build_state(obs)).unsqueeze(-1).expand(-1, self.num_agents)
        return log_prob, ent_c, ent_d, v_norm

    def update_from_rollout(self, buffer, *, use_warp_gae: bool = True) -> Dict[str, torch.Tensor]:
        """Compute GPU GAE and run PPO-clip epochs over a completed rollout buffer."""
        t = buffer.ptr
        if t < 1:
            raise ValueError("Cannot run MAPPO update on an empty rollout buffer")
        rewards = buffer.rewards[:t] * float(self.cfg.reward_scale)
        values = buffer.values[:t]
        boot = buffer.bootstrap_values[:t]
        terminated = buffer.terminated[:t]
        truncated = buffer.truncated[:t]
        alive = buffer.alive[:t]

        advantages, returns = compute_gae_v426(
            rewards, values, boot, terminated, truncated,
            gamma=self.cfg.gamma, gae_lambda=self.cfg.gae_lambda, use_warp=use_warp_gae,
        )
        if self.value_norm is not None:
            self.value_norm.update(returns, mask=alive)
            returns_t = self.value_norm.normalize(returns)
            old_values_t = self.value_norm.normalize(values)
        else:
            returns_t = returns
            old_values_t = values

        if self.cfg.normalize_advantage:
            m_f = alive.to(dtype=torch.float32)
            cnt = m_f.sum().clamp_min(1.0)
            adv_mean = (advantages * m_f).sum() / cnt
            adv_var = (((advantages - adv_mean) * m_f).square().sum() / cnt).clamp_min(1e-8)
            advantages = (advantages - adv_mean) / (adv_var.sqrt() + 1e-5)

        total_steps = t * buffer.num_envs
        obs_f = buffer.obs[:t].reshape(total_steps, self.num_agents, self.obs_dim)
        u_f = buffer.u_cont[:t].reshape(total_steps, self.num_agents, self.cont_dim)
        disc_f = buffer.act_disc[:t].reshape(total_steps, self.num_agents) if self.disc_dim > 0 else None
        old_lp_f = buffer.old_log_prob[:t].reshape(total_steps, self.num_agents)
        adv_f = advantages.reshape(total_steps, self.num_agents)
        ret_f = returns_t.reshape(total_steps, self.num_agents)
        old_v_f = old_values_t.reshape(total_steps, self.num_agents)
        alive_f = alive.reshape(total_steps, self.num_agents)

        num_mb = max(1, min(int(self.cfg.num_minibatches), total_steps))
        mb_size = max(1, total_steps // num_mb)

        acc_actor = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_critic = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_ent_c = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_ent_d = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_kl = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_clip = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_anorm = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_cnorm = torch.zeros((), dtype=torch.float32, device=self.device)
        n_mb_done = 0

        for _ in range(int(self.cfg.ppo_epochs)):
            perm = torch.randperm(total_steps, device=self.device)
            for mb_idx in range(num_mb):
                start = mb_idx * mb_size
                end = total_steps if mb_idx == num_mb - 1 else (mb_idx + 1) * mb_size
                idx = perm[start:end]
                b_obs = obs_f[idx]
                b_u = u_f[idx]
                b_disc = disc_f[idx] if disc_f is not None else None
                b_old_lp = old_lp_f[idx]
                b_adv = adv_f[idx]
                b_ret = ret_f[idx]
                b_old_v = old_v_f[idx]
                b_alive = alive_f[idx]
                m = b_alive.to(dtype=torch.float32)
                denom = m.sum().clamp_min(1.0)
                has_valid = b_alive.any()

                new_lp, ent_c, ent_d, v_pred = self.evaluate_actions(b_obs, b_u, b_disc, b_alive)
                log_ratio = (new_lp - b_old_lp).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * b_adv
                surr2 = ratio.clamp(1.0 - float(self.cfg.clip_eps), 1.0 + float(self.cfg.clip_eps)) * b_adv
                pg_loss = -(torch.minimum(surr1, surr2) * m).sum() / denom
                ent_c_m = (ent_c * m).sum() / denom
                ent_d_m = (ent_d * m).sum() / denom
                actor_loss = pg_loss - float(self.cfg.entropy_coef) * (ent_c_m + ent_d_m)

                if self.cfg.use_clipped_value_loss:
                    v_clipped = b_old_v + (v_pred - b_old_v).clamp(-float(self.cfg.value_clip_eps), float(self.cfg.value_clip_eps))
                    if self.cfg.use_huber_loss:
                        err_unclipped = F.huber_loss(v_pred, b_ret, reduction="none", delta=float(self.cfg.huber_delta))
                        err_clipped = F.huber_loss(v_clipped, b_ret, reduction="none", delta=float(self.cfg.huber_delta))
                    else:
                        err_unclipped = 0.5 * (v_pred - b_ret).square()
                        err_clipped = 0.5 * (v_clipped - b_ret).square()
                    v_err = torch.maximum(err_unclipped, err_clipped)
                else:
                    v_err = (
                        F.huber_loss(v_pred, b_ret, reduction="none", delta=float(self.cfg.huber_delta))
                        if self.cfg.use_huber_loss else 0.5 * (v_pred - b_ret).square()
                    )
                critic_loss = float(self.cfg.value_loss_coef) * (v_err * m).sum() / denom

                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                anorm = _clip_grad_norm_batched_or_global(
                    self._actor_params, self.cfg.grad_clip_norm, per_agent_dim0=False, num_agents=self.num_agents
                )
                self.actor_opt.step(has_valid)

                self.critic_opt.zero_grad(set_to_none=True)
                critic_loss.backward()
                cnorm = _clip_grad_norm_batched_or_global(
                    self._critic_params, self.cfg.grad_clip_norm, per_agent_dim0=False, num_agents=self.num_agents
                )
                self.critic_opt.step(has_valid)

                self.update_steps += 1
                n_mb_done += 1
                with torch.no_grad():
                    acc_actor.add_(actor_loss.detach())
                    acc_critic.add_(critic_loss.detach())
                    acc_ent_c.add_(ent_c_m.detach())
                    acc_ent_d.add_(ent_d_m.detach())
                    acc_kl.add_(((ratio - 1.0 - log_ratio) * m).sum() / denom)
                    acc_clip.add_((((ratio - 1.0).abs() > float(self.cfg.clip_eps)).to(torch.float32) * m).sum() / denom)
                    if anorm is not None:
                        acc_anorm.add_(anorm.detach())
                    if cnorm is not None:
                        acc_cnorm.add_(cnorm.detach())

        inv = 1.0 / float(max(n_mb_done, 1))
        return {
            "critic_loss": acc_critic * inv,
            "actor_loss": acc_actor * inv,
            "entropy_c": acc_ent_c * inv,
            "entropy_d": acc_ent_d * inv,
            "actor_grad_norm": acc_anorm * inv,
            "critic_grad_norm": acc_cnorm * inv,
            "approx_kl": acc_kl * inv,
            "clip_frac": acc_clip * inv,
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


__all__ = ["MAPPOConfigV426", "MAPPOV426", "ValueNormFP32", "_CentralizedValueCritic"]
