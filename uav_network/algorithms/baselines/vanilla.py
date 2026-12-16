"""Canonical Vanilla MATD3 & Vanilla MASAC Baselines + GPU-Resident FP16 Replay Buffer.

Paper & Library Provenance:
- Vanilla MATD3: Ackermann et al. (2019, arXiv:1910.01465), Fujimoto et al. (TD3, ICML 2018),
  Lowe et al. (MADDPG, NeurIPS 2017). Plain MLP [256, 256] ReLU, no BatchNorm/LayerNorm,
  twin centralized critics, policy delay d=2, target smoothing on continuous actions only,
  masked Straight-Through Gumbel-Softmax on discrete destination head.
- Vanilla MASAC: Haarnoja et al. (SAC v2, arXiv:1812.05905), Bettini et al. (BenchMARL, JMLR 2024).
  Plain MLP [256, 256] ReLU, TanhNormal (stable log-prob) + MaskedCategorical, dual alpha_c/alpha_d
  with dynamic discrete target entropy 0.5 * ln(max(K_valid, 1)), masked alpha_d loss over
  multi-option states (valid_counts > 1), clamped log_alpha [-10, 2], ST-Gumbel-Softmax.
- Parameter Sharing: Homogeneous Shared Actor + One-Hot Agent ID (BenchMARL / EPyMARL / Terry 2020)
  and Shared Twin Centralized Critic for team-reward 6-UAV cooperative search & relay.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Tuple

import torch
from uav_network.algorithms.core.vanilla_alive_v420 import alive as alive_v420,continuous as continuous_v420,destinations as destinations_v420
import torch.nn as nn
import torch.nn.functional as F

MASK_FILL_VALUE = torch.finfo(torch.float32).min
LOG_ALPHA_MIN = -10.0
LOG_ALPHA_MAX = 2.0


def build_plain_mlp(input_dim: int, hidden_sizes: Tuple[int, ...], output_dim: int) -> nn.Sequential:
    """Canonical plain MLP with ReLU activations — strictly NO BatchNorm or LayerNorm."""
    layers = []
    prev = input_dim
    for h in hidden_sizes:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        prev = h
    layers.append(nn.Linear(prev, output_dim))
    return nn.Sequential(*layers)


def append_one_hot_agent_id(obs: torch.Tensor) -> torch.Tensor:
    """Concatenate one-hot agent ID (N dims) to local observations: (B, N, O) -> (B, N, O+N)."""
    b, n, _ = obs.shape
    eye = torch.eye(n, device=obs.device, dtype=obs.dtype).unsqueeze(0).expand(b, n, n)
    return torch.cat([obs, eye], dim=-1)


def masked_st_gumbel_softmax(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    tau: float = 1.0,
    add_gumbel_noise: bool = True,
) -> torch.Tensor:
    """FP32 Masked Straight-Through Gumbel-Softmax (mask applied AFTER Gumbel noise)."""
    logits_f32 = logits.float()
    mask_bool = action_mask.bool()
    if add_gumbel_noise:
        u = torch.rand_like(logits_f32).clamp_(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        scaled = (logits_f32 + gumbel) / max(tau, 1e-4)
    else:
        scaled = logits_f32 / max(tau, 1e-4)
    masked_logits = scaled.masked_fill(~mask_bool, MASK_FILL_VALUE)
    y_soft = F.softmax(masked_logits, dim=-1)
    idx = masked_logits.argmax(dim=-1)
    y_hard = F.one_hot(idx, num_classes=logits_f32.shape[-1]).float()
    return y_hard - y_soft.detach() + y_soft


class GPUHybridReplayBuffer:
    """100% GPU-resident FP16/FP32 Replay Buffer (~3.4 GiB at 1M steps on Tesla T4)."""

    def __init__(
        self,
        capacity: int,
        num_agents: int,
        obs_dim: int,
        state_dim: int,
        cont_dim: int,
        disc_dim: int,
        device: torch.device,
    ) -> None:
        for name,value in dict(capacity=capacity,num_agents=num_agents,obs_dim=obs_dim,
                               state_dim=state_dim,cont_dim=cont_dim,disc_dim=disc_dim).items():
            if type(value) is not int or value<=0:raise ValueError(f'{name} must be a positive integer')
        self.capacity = int(capacity)
        self.num_agents = int(num_agents)
        self.device = device
        self.ptr = 0
        self.size = 0

        self.obs = torch.empty((capacity, num_agents, obs_dim), dtype=torch.float16, device=device)
        self.next_obs = torch.empty((capacity, num_agents, obs_dim), dtype=torch.float16, device=device)
        self.state = torch.empty((capacity, state_dim), dtype=torch.float16, device=device)
        self.next_state = torch.empty((capacity, state_dim), dtype=torch.float16, device=device)
        self.act_cont = torch.empty((capacity, num_agents, cont_dim), dtype=torch.float32, device=device)
        self.act_disc = torch.empty((capacity, num_agents, disc_dim), dtype=torch.float32, device=device)
        self.rewards = torch.empty((capacity, 1), dtype=torch.float32, device=device)
        self.dones = torch.empty((capacity, 1), dtype=torch.float32, device=device)
        self.mask = torch.empty((capacity, num_agents, disc_dim), dtype=torch.uint8, device=device)
        self.next_mask = torch.empty((capacity, num_agents, disc_dim), dtype=torch.uint8, device=device)

    @torch.no_grad()
    def add_batch(
        self,
        obs: torch.Tensor,
        state: torch.Tensor,
        act_cont: torch.Tensor,
        act_disc_onehot: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        next_state: torch.Tensor,
        dones: torch.Tensor,
        mask: torch.Tensor,
        next_mask: torch.Tensor,
    ) -> None:
        """Contiguous slice-copy insertion (zero scatter-index allocation)."""
        batch = int(obs.shape[0])
        if batch <= 0:
            return
        for value in (obs,next_obs,state,next_state):
            if not bool(torch.isfinite(value).all()) or bool((value.abs()>torch.finfo(torch.float16).max).any()):
                raise ValueError('FP16 replay observation/state must be finite and fit float16; use FP32 replay otherwise')
        for value in (act_cont,act_disc_onehot,rewards,dones):
            if not bool(torch.isfinite(value).all()):raise ValueError('Nonfinite replay transition')
        obs_d = obs.to(self.device, dtype=torch.float16, non_blocking=True)
        next_obs_d = next_obs.to(self.device, dtype=torch.float16, non_blocking=True)
        state_d = state.to(self.device, dtype=torch.float16, non_blocking=True)
        next_state_d = next_state.to(self.device, dtype=torch.float16, non_blocking=True)
        ac_d = act_cont.to(self.device, dtype=torch.float32, non_blocking=True)
        ad_d = act_disc_onehot.to(self.device, dtype=torch.float32, non_blocking=True)
        rew_d = rewards.view(batch, 1).to(self.device, dtype=torch.float32, non_blocking=True)
        done_d = dones.view(batch, 1).to(self.device, dtype=torch.float32, non_blocking=True)
        mask_d = mask.to(self.device, dtype=torch.uint8, non_blocking=True)
        next_mask_d = next_mask.to(self.device, dtype=torch.uint8, non_blocking=True)

        end = self.ptr + batch
        pairs = (
            (self.obs, obs_d),
            (self.next_obs, next_obs_d),
            (self.state, state_d),
            (self.next_state, next_state_d),
            (self.act_cont, ac_d),
            (self.act_disc, ad_d),
            (self.rewards, rew_d),
            (self.dones, done_d),
            (self.mask, mask_d),
            (self.next_mask, next_mask_d),
        )
        if batch>self.capacity:
            dropped=batch-self.capacity
            start=(self.ptr+dropped)%self.capacity
            pairs=tuple((dst,src[dropped:]) for dst,src in pairs)
            kept=self.capacity
        else:
            start=self.ptr
            kept=batch
        if start+kept <= self.capacity:
            s = slice(start, start+kept)
            for dst, src in pairs:
                dst[s].copy_(src, non_blocking=True)
        else:
            n1 = self.capacity - start
            n2 = kept - n1
            for dst, src in pairs:
                dst[start :].copy_(src[:n1], non_blocking=True)
                dst[:n2].copy_(src[n1:], non_blocking=True)

        self.ptr = end % self.capacity
        self.size = min(self.size + batch, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        if self.size==0:raise ValueError('Cannot sample empty replay')
        if type(batch_size) is not int or batch_size<=0:raise ValueError('batch_size must be a positive integer')
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return {
            "obs": self.obs[idx].float(),
            "next_obs": self.next_obs[idx].float(),
            "state": self.state[idx].float(),
            "next_state": self.next_state[idx].float(),
            "act_cont": self.act_cont[idx],
            "act_disc": self.act_disc[idx],
            "rewards": self.rewards[idx],
            "dones": self.dones[idx],
            "mask": self.mask[idx].bool(),
            "next_mask": self.next_mask[idx].bool(),
        }

    def vram_bytes(self) -> int:
        tensors = (
            self.obs, self.next_obs, self.state, self.next_state,
            self.act_cont, self.act_disc, self.rewards, self.dones,
            self.mask, self.next_mask,
        )
        return sum(t.element_size() * t.nelement() for t in tensors)


class SharedTwinCentralizedCritic(nn.Module):
    """Canonical Twin Centralized Critic Q1(s, a_1..N), Q2(s, a_1..N) with plain MLP [256, 256]."""

    def __init__(
        self,
        state_dim: int,
        num_agents: int,
        cont_dim: int,
        disc_dim: int,
        hidden_sizes: Tuple[int, ...] = (256, 256),
    ) -> None:
        super().__init__()
        in_dim = state_dim + num_agents * (cont_dim + disc_dim)
        self.q1 = build_plain_mlp(in_dim, hidden_sizes, 1)
        self.q2 = build_plain_mlp(in_dim, hidden_sizes, 1)

    def _pack(self, state: torch.Tensor, act_cont: torch.Tensor, act_disc: torch.Tensor) -> torch.Tensor:
        b = state.shape[0]
        return torch.cat([state, act_cont.reshape(b, -1), act_disc.reshape(b, -1)], dim=-1)

    def forward(
        self, state: torch.Tensor, act_cont: torch.Tensor, act_disc: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._pack(state, act_cont, act_disc)
        return self.q1(x), self.q2(x)

    def q1_only(self, state: torch.Tensor, act_cont: torch.Tensor, act_disc: torch.Tensor) -> torch.Tensor:
        return self.q1(self._pack(state, act_cont, act_disc))


class VanillaDeterministicHybridActor(nn.Module):
    """Canonical MATD3 Shared Actor (Plain MLP [256, 256] ReLU, tanh continuous + logits discrete)."""

    def __init__(
        self,
        obs_dim: int,
        num_agents: int,
        cont_dim: int,
        disc_dim: int,
        hidden_sizes: Tuple[int, ...] = (256, 256),
    ) -> None:
        super().__init__()
        self.backbone = build_plain_mlp(obs_dim + num_agents, hidden_sizes[:-1], hidden_sizes[-1])
        self.cont_head = nn.Linear(hidden_sizes[-1], cont_dim)
        self.disc_head = nn.Linear(hidden_sizes[-1], disc_dim)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.backbone(append_one_hot_agent_id(obs)))
        return continuous_v420(torch.tanh(self.cont_head(h)),obs), self.disc_head(h)


class VanillaMATD3:
    """Canonical Vanilla MATD3 (Shared Actor + One-Hot ID, Shared Twin Centralized Critic)."""

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        num_agents: int,
        cont_dim: int = 2,
        disc_dim: int = 7,
        hidden_sizes: Tuple[int, ...] = (256, 256),
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_delay: int = 2,
        exploration_noise_std: float = 0.1,
        target_noise_std: float = 0.2,
        target_noise_clip: float = 0.5,
        gumbel_tau: float = 1.0,
        grad_clip_norm: float = 0.5,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.policy_delay = policy_delay
        self.exploration_noise_std = exploration_noise_std
        self.target_noise_std = target_noise_std
        self.target_noise_clip = target_noise_clip
        self.gumbel_tau = gumbel_tau
        self.grad_clip_norm = grad_clip_norm
        self.total_updates = 0

        self.actor = VanillaDeterministicHybridActor(obs_dim, num_agents, cont_dim, disc_dim, hidden_sizes).to(self.device)
        self.target_actor = copy.deepcopy(self.actor).to(self.device)
        self.critic = SharedTwinCentralizedCritic(state_dim, num_agents, cont_dim, disc_dim, hidden_sizes).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        for p in self.target_actor.parameters():
            p.requires_grad_(False)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        use_fused = self.device.type == 'cuda'
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr, fused=use_fused)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr, fused=use_fused)

    @torch.no_grad()
    def act(
        self, obs: torch.Tensor, action_mask: torch.Tensor, explore: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mu_cont, logits_disc = self.actor(obs)
        if explore:
            mu_cont = (mu_cont + torch.randn_like(mu_cont) * self.exploration_noise_std).clamp(-1.0, 1.0)
            disc_oh = masked_st_gumbel_softmax(logits_disc, action_mask, tau=self.gumbel_tau, add_gumbel_noise=True)
        else:
            masked_logits = logits_disc.masked_fill(~action_mask.bool(), MASK_FILL_VALUE)
            disc_oh = F.one_hot(masked_logits.argmax(dim=-1), num_classes=logits_disc.shape[-1]).float()
        return mu_cont, disc_oh

    def update(self, batch: Dict[str, torch.Tensor], return_metrics: bool = True) -> Dict[str, float]:
        obs, next_obs = batch["obs"], batch["next_obs"]
        active=alive_v420(obs)
        if not bool(active.any()):return {}
        self.total_updates += 1
        team=active.any(-1,keepdim=True).float()
        state, next_state = batch["state"], batch["next_state"]
        act_cont, act_disc = batch["act_cont"], batch["act_disc"]
        rewards, dones = batch["rewards"], batch["dones"]
        mask, next_mask = destinations_v420(batch["mask"],obs), destinations_v420(batch["next_mask"],next_obs)

        with torch.no_grad():
            next_cont, next_logits = self.target_actor(next_obs)
            noise = (torch.randn_like(next_cont) * self.target_noise_std).clamp(
                -self.target_noise_clip, self.target_noise_clip
            )
            next_cont = continuous_v420((next_cont + noise).clamp(-1.0, 1.0),next_obs)
            masked_next_logits = next_logits.masked_fill(~next_mask, MASK_FILL_VALUE)
            next_disc = F.one_hot(masked_next_logits.argmax(dim=-1), num_classes=next_logits.shape[-1]).float()
            tq1, tq2 = self.target_critic(next_state, next_cont, next_disc)
            target_q = rewards + self.gamma * (1.0 - dones) * torch.minimum(tq1, tq2)

        q1, q2 = self.critic(state, act_cont, act_disc)
        critic_loss = (((q1-target_q).square()+(q2-target_q).square())*team).sum()/team.sum().clamp_min(1)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        if self.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip_norm)
        self.critic_opt.step()

        actor_loss_t = None
        if self.total_updates % self.policy_delay == 0:
            for p in self.critic.parameters():
                p.requires_grad_(False)
            pred_cont, pred_logits = self.actor(obs)
            pred_disc = masked_st_gumbel_softmax(pred_logits, mask, tau=self.gumbel_tau, add_gumbel_noise=True)
            actor_loss_t = -(self.critic.q1_only(state, pred_cont, pred_disc)*team).sum()/team.sum().clamp_min(1)
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss_t.backward()
            if self.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip_norm)
            self.actor_opt.step()
            for p in self.critic.parameters():
                p.requires_grad_(True)

            self._soft_update(self.actor, self.target_actor)
            self._soft_update(self.critic, self.target_critic)

        if not return_metrics:
            return {}
        metrics = {"critic_loss": float(critic_loss.item()), "q1_mean": float(q1.mean().item())}
        if actor_loss_t is not None:
            metrics["actor_loss"] = float(actor_loss_t.item())
        return metrics

    @torch.no_grad()
    def _soft_update(self, src: nn.Module, dst: nn.Module) -> None:
        src_p = [p.data for p in src.parameters()]
        dst_p = [p.data for p in dst.parameters()]
        if hasattr(torch, "_foreach_lerp_"):
            torch._foreach_lerp_(dst_p, src_p, self.tau)
        else:
            for ps, pd in zip(src_p, dst_p):
                pd.mul_(1.0 - self.tau).add_(ps, alpha=self.tau)

# Public backward-compatible MASAC re-exports must be lazy: eager import here
# makes `import vanilla_masac` fail while vanilla_masac is importing the base
# actor/critic utilities from this module (D2-C18).
def __getattr__(name: str):
    if name in ("VanillaStochasticHybridActor", "VanillaMASAC"):
        from uav_network.algorithms.baselines import vanilla_masac
        return getattr(vanilla_masac, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
