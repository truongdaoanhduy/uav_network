"""BenchMARL-style joint-policy MASAC, per-agent entropy and SAC-v2 targets.

The optional masked categorical branch is a documented ST-Gumbel UAV extension.
With disc_dim=0 this is the continuous baseline; there is no target actor.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import BaseAgent, categorical, frozen, masked_mean


def squashed_gaussian(mean, scale, deterministic=False):
    normal = torch.distributions.Normal(mean, scale)
    z = mean if deterministic else normal.rsample()
    cont = z.tanh()
    log_jacobian = 2 * (math.log(2.0) - z - F.softplus(-2*z))
    log_prob = (normal.log_prob(z) - log_jacobian).sum(-1)
    return cont, log_prob, z


class MASAC(BaseAgent):
    def __init__(self, cfg):
        super().__init__(cfg, stochastic=True)
        self.log_alpha_cont = nn.Parameter(torch.tensor(math.log(cfg.alpha_init),
                                                       device=cfg.device))
        self.log_alpha_disc = nn.Parameter(torch.tensor(math.log(cfg.alpha_init),
                                                       device=cfg.device))
        self.alpha_opt = torch.optim.Adam([self.log_alpha_cont, self.log_alpha_disc],
                                          lr=cfg.alpha_lr)

    @property
    def alpha_cont(self):
        return self.log_alpha_cont.detach().exp()

    @property
    def alpha_disc(self):
        return self.log_alpha_disc.detach().exp()

    def policy(self, raw_obs, deterministic=False):
        mean, scale, logits = self.actor(self.obs_stats(raw_obs))
        cont, lp_c, z = squashed_gaussian(mean, scale, deterministic)
        cont = self.canonical_cont(cont, raw_obs)
        alive = self.alive(raw_obs)
        lp_c = torch.where(alive, lp_c, 0)
        if self.cfg.disc_dim:
            valid = self.valid_routes(raw_obs)
            oh, index, lp_d, expected_lp_d = categorical(logits, valid, self.cfg.gumbel_tau,
                                                        sample=not deterministic)
            action = torch.cat((cont, oh), -1)
        else:
            action, index = cont, None
            lp_d = expected_lp_d = torch.zeros_like(lp_c)
        return action, lp_c, lp_d, expected_lp_d, z, mean, index

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        action, _, _, _, _, _, index = self.policy(obs, deterministic)
        return action[..., :self.cfg.cont_dim], index

    @torch.no_grad()
    def bellman_target(self, raw_next, reward, terminated):
        action, lp_c, lp_d, _, _, _, _ = self.policy(raw_next)
        q1, q2 = self.critic_target(self.obs_stats(raw_next), action)
        soft_q = torch.minimum(q1, q2) - self.alpha_cont*lp_c - self.alpha_disc*lp_d
        # Preserve each agent's entropy; do not sum it over the whole team.
        return reward + self.cfg.gamma * (~terminated).float() * soft_q

    def update(self, batch):
        raw, nxt, obs, _, action, reward, terminal, valid = self.prepare(batch)
        if not valid.any():
            return dict(skipped_all_invalid=True, actor_updated=False)
        target = self.bellman_target(nxt, reward, terminal)
        loss_q, q_grad = self.critic_step(obs, action, target, valid)
        with frozen(self.critic):
            pi_action, lp_c, _, expected_lp_d, _, _, _ = self.policy(raw)
            q1, q2 = self.critic(obs, pi_action)
            loss_actor = masked_mean(self.alpha_cont*lp_c + self.alpha_disc*expected_lp_d
                                     - torch.minimum(q1, q2), valid)
            self.actor_opt.zero_grad(set_to_none=True)
            loss_actor.backward()
            actor_grad = self.optimize(self.actor, self.actor_opt, valid, actor=True)
        self.actor_updates += 1
        if not self.cfg.fixed_alpha:
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss = -self.log_alpha_cont * masked_mean(lp_c.detach()-self.cfg.cont_dim, valid)
            if self.cfg.disc_dim:
                choices = self.valid_routes(raw).sum(-1)
                adjustable = valid & (choices > 1)
                if adjustable.any():
                    desired_entropy = .2 * choices.float().log()
                    alpha_loss = alpha_loss - self.log_alpha_disc * masked_mean(
                        expected_lp_d.detach() + desired_entropy, adjustable)
            alpha_loss.backward()
            self.alpha_opt.step()
        self.update_target(self.critic, self.critic_target, valid.any(0), actor=False)
        return dict(critic_loss=float(loss_q), critic_grad_norm=q_grad,
                    actor_loss=float(loss_actor.detach()), actor_grad_norm=actor_grad,
                    alpha_cont=float(self.alpha_cont), alpha_disc=float(self.alpha_disc),
                    actor_updated=True, critic_updates=self.critic_updates,
                    actor_updates=self.actor_updates)
