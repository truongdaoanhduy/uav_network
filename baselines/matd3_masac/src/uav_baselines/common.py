"""Shared masks, checkpoint contract, optimizer/target helpers and hybrid extension."""
from contextlib import contextmanager
from dataclasses import asdict
import copy
import torch
from torch import nn
from torch.nn import functional as F
from .networks import Actor, TwinCritic, ObservationStats


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def independent_or_shared_loss(x, mask, shared):
    if shared:
        return masked_mean(x, mask)
    # Each independent optimizer receives its own sample-mean objective.
    return ((x * mask).sum(0) / mask.sum(0).clamp_min(1)).sum()


@contextmanager
def frozen(module):
    flags = [p.requires_grad for p in module.parameters()]
    try:
        module.requires_grad_(False)
        yield
    finally:
        for p, enabled in zip(module.parameters(), flags):
            p.requires_grad_(enabled)


def categorical(logits, valid, tau=1.0, sample=True):
    """Optional UAV hybrid ST-Gumbel branch; not original continuous MATD3/SAC."""
    masked = logits.masked_fill(~valid, -torch.inf)
    log_probs = F.log_softmax(masked, dim=-1)
    probs = log_probs.exp()
    safe_log = log_probs.masked_fill(~valid, 0)
    if sample:
        u = torch.rand_like(logits).clamp(1e-6, 1-1e-6)
        gumbel = -torch.log(-torch.log(u))
        soft = F.softmax(((logits + gumbel) / tau).masked_fill(~valid, -torch.inf), -1)
        index = soft.argmax(-1)
        hard = F.one_hot(index, logits.shape[-1]).float()
        onehot = hard - soft.detach() + soft
    else:
        index = masked.argmax(-1)
        onehot = F.one_hot(index, logits.shape[-1]).float()
    sample_log_prob = safe_log.gather(-1, index[..., None]).squeeze(-1)
    expected_log_prob = (probs * safe_log).sum(-1)
    return onehot, index, sample_log_prob, expected_log_prob


class BaseAgent(nn.Module):
    def __init__(self, cfg, stochastic):
        super().__init__()
        self.cfg = cfg
        self.actor = Actor(cfg, stochastic=stochastic)
        self.critic = TwinCritic(cfg)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.obs_stats = ObservationStats(cfg)
        self.to(device=cfg.device, dtype=torch.float32)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.critic_updates = 0
        self.actor_updates = 0

    def alive(self, obs):
        if self.cfg.alive_index is None:
            return torch.ones(obs.shape[:2], dtype=torch.bool, device=obs.device)
        return obs[..., self.cfg.alive_index] > .5

    def valid_routes(self, obs):
        valid = (obs[..., -self.cfg.disc_dim:] > .5) & self.alive(obs)[..., None]
        valid = valid.clone(); valid[..., 0] = True
        return valid

    def canonical_cont(self, cont, obs):
        # World receives box commands. Any physical projection belongs to env transition.
        # Replay stores these same commands, never projected actions with box log-prob.
        dead = torch.zeros_like(cont)
        if self.cfg.alive_index is not None and self.cfg.cont_dim > 2:
            dead[..., 2:] = -1
        return torch.where(self.alive(obs)[..., None], cont, dead)

    def prepare(self, batch):
        b = {k: v.to(self.cfg.device) for k, v in batch.items()}
        obs, nxt = b['obs'].float(), b['next_obs'].float()
        if obs.ndim != 3 or obs.shape[1:] != (self.cfg.agents, self.cfg.obs_dim):
            raise ValueError('Observation shape does not match config')
        valid = b.get('valid_mask', torch.ones(obs.shape[0], device=obs.device)).bool()
        if valid.ndim == 1:
            valid = valid[:, None].expand(-1, self.cfg.agents)
        valid = valid & self.alive(obs)
        reward = b['reward'].float()
        terminated = b['terminated'].bool()
        if reward.ndim == 1:
            reward = reward[:, None].expand(-1, self.cfg.agents)
        if terminated.ndim == 1:
            terminated = terminated[:, None].expand(-1, self.cfg.agents)
        if reward.shape != valid.shape or terminated.shape != valid.shape:
            raise ValueError('reward/terminated must have shape [B] or [B,N]')
        action = b['act_cont'].float()
        if self.cfg.disc_dim:
            action = torch.cat((action, F.one_hot(b['act_disc'].long(), self.cfg.disc_dim).float()), -1)
        return obs, nxt, self.obs_stats(obs), self.obs_stats(nxt), action, reward*self.cfg.reward_scale, terminated, valid

    def critic_step(self, obs, action, target, valid):
        q1, q2 = self.critic(obs, action)
        loss = independent_or_shared_loss((q1-target).square() + (q2-target).square(),
                                           valid, self.cfg.share_critic)
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = self.optimize(self.critic, self.critic_opt, valid, actor=False)
        self.critic_updates += 1
        return loss.detach(), grad_norm

    def optimize(self, module, opt, valid, actor):
        active = valid.any(0)
        shared = self.cfg.share_actor if actor else self.cfg.share_critic
        groups = [list(module.parameters())] if shared else [
            list(module.nets[i].parameters()) if actor else
            list(module.q1[i].parameters()) + list(module.q2[i].parameters())
            for i in range(self.cfg.agents)]
        norms = []
        for i, params in enumerate(groups):
            enabled = bool(active.any()) if shared else bool(active[i])
            if not enabled:
                for p in params: p.grad = None
                continue
            grads = [p.grad for p in params if p.grad is not None]
            if any(not torch.isfinite(g).all() for g in grads):
                raise FloatingPointError('Nonfinite gradient; optimizer step rejected')
            if self.cfg.max_grad_norm > 0:
                norm = nn.utils.clip_grad_norm_(params, self.cfg.max_grad_norm)
            else:
                norm = torch.sqrt(sum(g.square().sum() for g in grads))
            norms.append(float(norm))
        opt.step()
        return max(norms, default=0.0)

    @torch.no_grad()
    def update_target(self, source, target, active, actor):
        shared = self.cfg.share_actor if actor else self.cfg.share_critic
        if shared:
            pairs = [(source, target)] if bool(active.any()) else []
        elif actor:
            pairs = [(source.nets[i], target.nets[i]) for i in range(self.cfg.agents) if active[i]]
        else:
            pairs = [(a[i], b[i]) for a,b in ((source.q1,target.q1),(source.q2,target.q2))
                     for i in range(self.cfg.agents) if active[i]]
        for online, frozen_target in pairs:
            for p, pt in zip(online.parameters(), frozen_target.parameters()):
                pt.lerp_(p, self.cfg.tau)

    def checkpoint(self):
        state = dict(schema='MATD3_MASAC_FOCUS_V1', algorithm=type(self).__name__,
                     config=asdict(self.cfg), model=self.state_dict(),
                     actor_opt=self.actor_opt.state_dict(), critic_opt=self.critic_opt.state_dict(),
                     critic_updates=self.critic_updates, actor_updates=self.actor_updates,
                     rng=torch.get_rng_state())
        if hasattr(self, 'alpha_opt'):
            state['alpha_opt'] = self.alpha_opt.state_dict()
        # state_dict tensors alias live storage; callers may serialize later.
        return copy.deepcopy(state)

    def restore(self, state, restore_rng=True):
        expected = asdict(self.cfg); actual = dict(state['config'])
        # Focused V1 checkpoints predating independent activation overrides
        # used the existing shared activation field for both networks.
        actual.setdefault('actor_activation', None)
        actual.setdefault('critic_activation', None)
        expected.pop('device'); actual.pop('device')
        if (state.get('schema') != 'MATD3_MASAC_FOCUS_V1' or
                state['algorithm'] != type(self).__name__ or actual != expected):
            raise ValueError('Checkpoint semantic config mismatch; nothing loaded')
        self.load_state_dict(state['model'])
        self.actor_opt.load_state_dict(state['actor_opt'])
        self.critic_opt.load_state_dict(state['critic_opt'])
        if hasattr(self, 'alpha_opt'):
            self.alpha_opt.load_state_dict(state['alpha_opt'])
        self.critic_updates, self.actor_updates = state['critic_updates'], state['actor_updates']
        if restore_rng: torch.set_rng_state(state['rng'].cpu())
