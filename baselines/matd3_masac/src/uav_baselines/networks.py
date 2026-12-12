"""Decentralized actors and twin centralized critics, plain torch FP32."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    def __init__(self, inputs, outputs, hidden, activation="tanh", layer_norm=False):
        super().__init__()
        act = nn.Tanh if activation == "tanh" else nn.ReLU
        layers = []
        for din in (inputs, hidden):
            layers.append(nn.Linear(din, hidden))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden))
            layers.append(act())
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, outputs)

    def forward(self, x):
        return self.head(self.body(x))


class Actor(nn.Module):
    def __init__(self, cfg, stochastic=False):
        super().__init__()
        self.cfg, self.stochastic = cfg, stochastic
        outputs = cfg.cont_dim * (2 if stochastic else 1) + cfg.disc_dim
        self.nets = nn.ModuleList([MLP(cfg.obs_dim, outputs, cfg.hidden, cfg.actor_activation or cfg.activation,
                                      cfg.actor_layer_norm)
                                   for _ in range(1 if cfg.share_actor else cfg.agents)])

    def forward(self, obs):
        if self.cfg.share_actor:
            raw = self.nets[0](obs)
        else:
            raw = torch.stack([net(obs[:, i]) for i, net in enumerate(self.nets)], dim=1)
        c = self.cfg.cont_dim
        if self.stochastic:
            # TensorDict biased_softplus_1.0 has min_val=.01; the separate
            # NormalParamExtractor clamp_min(1e-4) is therefore inactive here.
            scale = F.softplus(raw[..., c:2*c] + math.log(math.expm1(.99))) + .01
            return raw[..., :c], scale, raw[..., 2*c:]
        return raw[..., :c], raw[..., c:]


class TwinCritic(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        din = cfg.agents * (cfg.obs_dim + cfg.action_dim)
        count = 1 if cfg.share_critic else cfg.agents
        self.q1 = nn.ModuleList([MLP(din, 1, cfg.hidden, cfg.critic_activation or cfg.activation,
                                    cfg.critic_layer_norm) for _ in range(count)])
        self.q2 = nn.ModuleList([MLP(din, 1, cfg.hidden, cfg.critic_activation or cfg.activation,
                                    cfg.critic_layer_norm) for _ in range(count)])

    def forward(self, obs, action):
        x = torch.cat((obs.flatten(1), action.flatten(1)), dim=-1)
        values = []
        for nets in (self.q1, self.q2):
            q = torch.cat([net(x) for net in nets], dim=-1)
            if self.cfg.share_critic:
                q = q.expand(-1, self.cfg.agents)
            values.append(q)
        return tuple(values)


class ObservationStats(nn.Module):
    """Fit from collected warmup observations, then freeze for training/evaluation."""
    def __init__(self, cfg):
        super().__init__()
        self.enabled, self.clip = cfg.obs_normalization, cfg.obs_clip
        self.register_buffer("count", torch.zeros((), dtype=torch.float32))
        self.register_buffer("mean", torch.zeros(cfg.obs_dim, dtype=torch.float32))
        self.register_buffer("m2", torch.zeros(cfg.obs_dim, dtype=torch.float32))

    @torch.no_grad()
    def observe(self, obs, alive):
        x = obs[alive].float()
        if not self.enabled or x.numel() == 0:
            return
        n = x.shape[0]
        delta = x.mean(0) - self.mean
        total = self.count + n
        self.m2.add_((x - x.mean(0)).square().sum(0) + delta.square()*self.count*n/total)
        self.mean.add_(delta * n/total)
        self.count.copy_(total)

    def forward(self, obs):
        if not self.enabled:
            return obs.float()
        if self.count < 1:
            raise RuntimeError("Fit observation statistics on training warmup before acting/updating")
        scale = (self.m2 / self.count).clamp_min(1e-6).sqrt().float()
        return ((obs.float() - self.mean.float()) / scale).clamp(-self.clip, self.clip)
