"""Shared MASAC BatchNorm variant; preserve SAC objective and density mapping."""
import copy
from dataclasses import asdict, dataclass
import torch
from torch import nn
from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
from baselines_clean.masac_components_v414 import MASACConfig
from baselines_clean.matd3_components_v414 import _TwinCentralizedCritic
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32
from baselines_clean.hidden_norm_v421 import (
    KINDS, normalized_copy, batchnorm_inference, batchnorm_sample_mask, copy_running_stats,
)


@dataclass
class BatchNormMASACConfigV423(MASACConfig):
    hidden_norm: str = "batchnorm"
    experiment_version: str = "V423_BATCHNORM_NO_ROUTE_1"


class PolicySafeTwinCriticV423(_TwinCentralizedCritic):
    def __init__(self, reference, kind):
        nn.Module.__init__(self)
        self.num_agents = reference.num_agents
        self.q_in_dim = reference.q_in_dim
        self.share_critic = reference.share_critic
        self.q1 = normalized_copy(reference.q1, kind)
        self.q2 = normalized_copy(reference.q2, kind)

    def forward(self, q_in):
        # The base SAC update freezes critic parameters during its actor phase.
        # Those policy-gradient queries must not update critic running statistics.
        if not torch.is_grad_enabled() or not any(p.requires_grad for p in self.q1.parameters()):
            with batchnorm_inference(self):
                return super().forward(q_in)
        return super().forward(q_in)


class BatchNormMASACV423(CanonicalMASACFP32):
    def __init__(self, config=None, *, device="cpu", **kwargs):
        if config is not None and kwargs:
            raise ValueError("Pass config or keyword fields")
        cfg = config or BatchNormMASACConfigV423(**kwargs)
        if cfg.hidden_norm not in KINDS:
            raise ValueError("Unsupported hidden_norm")
        super().__init__(cfg, device=device)
        if not self.share_actor or not self.share_critic:
            raise ValueError("V423 BatchNorm requires shared actor/critic")
        self.actor.mlp = normalized_copy(self.actor.mlp, cfg.hidden_norm)
        self.critic = PolicySafeTwinCriticV423(self.critic, cfg.hidden_norm)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = ZeroDriftMaskedAdamFP32(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = ZeroDriftMaskedAdamFP32(self.critic.parameters(), lr=cfg.critic_lr)
        self._actor_params = tuple(self.actor.parameters())
        self._critic_params = tuple(self.critic.parameters())
        self._target_critic_params = tuple(self.target_critic.parameters())
        self.target_critic.eval()

    def train(self, mode=True):
        super().train(mode)
        self.target_critic.eval()
        return self

    @torch.no_grad()
    def act(self, obs, **kwargs):
        with batchnorm_inference(self.actor):
            return super().act(obs, **kwargs)

    def _sample_policy(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            with batchnorm_inference(self.actor):
                return super()._sample_policy(*args, **kwargs)
        return super()._sample_policy(*args, **kwargs)

    def update(self, batch):
        valid = self.adapter.get_alive_mask(batch["obs"], batch.get("alive_mask"))
        vm = batch.get("valid_mask")
        if vm is not None:
            valid = valid & vm.reshape(valid.shape[0]).bool().unsqueeze(-1)
        with batchnorm_sample_mask(self.actor, valid.reshape(-1)), \
             batchnorm_sample_mask(self.critic, valid.any(-1)):
            result = super().update(batch)
        copy_running_stats(self.critic, self.target_critic, valid.any(), tau=self.cfg.tau)
        return result

    def load(self, path, *, load_optimizers=True):
        from baselines_clean.checkpoint_v423 import load_checkpoint_v423
        return load_checkpoint_v423(self,path,load_optimizers=load_optimizers)
