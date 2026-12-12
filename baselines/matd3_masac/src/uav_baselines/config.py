"""Explicit choices; no hidden preset overrides or saturation hard-cap."""
from dataclasses import asdict, dataclass
import math


@dataclass
class Config:
    agents: int = 6
    obs_dim: int = 90
    cont_dim: int = 4
    disc_dim: int = 0
    alive_index: int | None = None
    hidden: int = 256
    activation: str = "tanh"
    actor_activation: str | None = None
    critic_activation: str | None = None
    share_actor: bool = True
    share_critic: bool = True
    actor_layer_norm: bool = False
    critic_layer_norm: bool = False
    obs_normalization: bool = False
    obs_clip: float = 10.0
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    alpha_init: float = 1.0
    fixed_alpha: bool = False
    reward_scale: float = 1.0
    policy_delay: int = 2
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    exploration_noise: float = 0.1
    max_grad_norm: float = 10.0
    logit_l2_weight: float = 0.0
    logit_deadzone: float = 0.0
    gumbel_tau: float = 1.0
    device: str = "cpu"

    def __post_init__(self):
        if min(self.agents, self.obs_dim, self.cont_dim, self.hidden, self.policy_delay) < 1:
            raise ValueError("dimensions and policy_delay must be positive")
        if self.disc_dim < 0 or self.disc_dim > self.obs_dim:
            raise ValueError("invalid discrete dimension")
        if self.alive_index is not None and not 0 <= self.alive_index < self.obs_dim:
            raise ValueError("alive_index outside observation")
        if self.activation not in ("tanh", "relu"):
            raise ValueError("activation must be tanh or relu")
        if any(value not in (None,"tanh","relu") for value in (self.actor_activation,self.critic_activation)):
            raise ValueError("actor/critic activation must be tanh, relu or None")
        for key, value in asdict(self).items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"nonfinite config: {key}")
        if not (0 <= self.gamma <= 1 and 0 < self.tau <= 1):
            raise ValueError("invalid gamma/tau")
        if min(self.actor_lr, self.critic_lr, self.alpha_lr, self.alpha_init,
               self.reward_scale, self.obs_clip, self.gumbel_tau) <= 0:
            raise ValueError("rates, alpha, scale, clip and temperature must be positive")
        if min(self.policy_noise, self.noise_clip, self.exploration_noise,
               self.max_grad_norm, self.logit_l2_weight, self.logit_deadzone) < 0:
            raise ValueError("noise, gradient bound and logit regularizer cannot be negative")

    @property
    def action_dim(self):
        return self.cont_dim + self.disc_dim
