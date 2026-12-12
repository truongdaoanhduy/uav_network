"""MATD3: BenchMARL CTDE models + author counterfactual actor objective + TD3."""
import copy
import torch
from torch.nn import functional as F
from .common import BaseAgent, categorical, frozen, independent_or_shared_loss


class MATD3(BaseAgent):
    def __init__(self, cfg):
        super().__init__(cfg, stochastic=False)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.register_buffer('pending_critic_agents', torch.zeros(cfg.agents, dtype=torch.bool,
                                                                 device=cfg.device))

    def policy(self, raw_obs, target=False, sample_route=False):
        net = self.actor_target if target else self.actor
        z, logits = net(self.obs_stats(raw_obs))
        cont = self.canonical_cont(z.tanh(), raw_obs)
        if self.cfg.disc_dim:
            oh, idx, _, _ = categorical(logits, self.valid_routes(raw_obs),
                                       self.cfg.gumbel_tau, sample=sample_route)
            action = torch.cat((cont, oh), -1)
        else:
            action, idx = cont, None
        return action, z, idx

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        action, _, index = self.policy(obs, sample_route=not deterministic)
        cont = action[..., :self.cfg.cont_dim]
        if not deterministic:
            cont = self.canonical_cont((cont + torch.randn_like(cont)*self.cfg.exploration_noise)
                                       .clamp(-1, 1), obs)
        return cont, index

    @torch.no_grad()
    def bellman_target(self, raw_next, reward, terminated, noise=None):
        action, _, _ = self.policy(raw_next, target=True)
        cont = action[..., :self.cfg.cont_dim]
        if noise is None:
            noise = torch.randn_like(cont) * self.cfg.policy_noise
        cont = self.canonical_cont((cont + noise.clamp(-self.cfg.noise_clip, self.cfg.noise_clip))
                                   .clamp(-1, 1), raw_next)
        action = torch.cat((cont, action[..., self.cfg.cont_dim:]), -1)
        q1, q2 = self.critic_target(self.obs_stats(raw_next), action)
        return reward + self.cfg.gamma * (~terminated).float() * torch.minimum(q1, q2)

    def counterfactual_q(self, norm_obs, replay_action, policy_action):
        # Own action carries gradient; teammate replay actions are fixed.
        values = []
        for i in range(self.cfg.agents):
            joint = replay_action.detach().clone()
            joint[:, i] = policy_action[:, i]
            values.append(self.critic(norm_obs, joint)[0][:, i])
        return torch.stack(values, dim=1)

    def update(self, batch):
        raw, nxt, obs, _, action, reward, terminal, valid = self.prepare(batch)
        if not valid.any():
            return dict(skipped_all_invalid=True, actor_updated=False)
        target = self.bellman_target(nxt, reward, terminal)
        loss_q, q_grad = self.critic_step(obs, action, target, valid)
        self.pending_critic_agents.logical_or_(valid.any(0))
        metrics = dict(critic_loss=float(loss_q), critic_grad_norm=q_grad,
                       actor_updated=False, critic_updates=self.critic_updates)
        if self.critic_updates % self.cfg.policy_delay == 0:
            with frozen(self.critic):
                policy_action, z, _ = self.policy(raw, sample_route=True)
                q = self.counterfactual_q(obs, action, policy_action)
                raw_penalty = F.relu(z.abs() - self.cfg.logit_deadzone).square().mean(-1)
                penalty = independent_or_shared_loss(raw_penalty, valid, self.cfg.share_actor)
                loss_actor = independent_or_shared_loss(-q + self.cfg.logit_l2_weight*raw_penalty,
                                                        valid, self.cfg.share_actor)
                self.actor_opt.zero_grad(set_to_none=True)
                loss_actor.backward()
                actor_grad = self.optimize(self.actor, self.actor_opt, valid, actor=True)
            self.actor_updates += 1
            self.update_target(self.actor, self.actor_target, valid.any(0), actor=True)
            self.update_target(self.critic, self.critic_target, self.pending_critic_agents, actor=False)
            self.pending_critic_agents.zero_()
            metrics.update(actor_updated=True, actor_loss=float(loss_actor.detach()),
                           logit_penalty=float(penalty.detach()), actor_grad_norm=actor_grad)
        metrics['actor_updates'] = self.actor_updates
        return metrics
