"""Owner-authorized shared MATD3 hidden-norm ablation, isolated from V420.

    Linear -> Norm -> ReLU, repeated twice; original output/action mapping.
    BatchNorm targets stay in eval mode. Rollout actor and actor-loss critic
    use frozen running statistics; target statistics copy on delayed EMA steps.
"""
import copy
from dataclasses import dataclass, asdict

import torch
from torch import nn

from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32, MATD3Config
from baselines_clean.matd3_components_v414 import _TwinCentralizedCritic
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32
from baselines_clean.hidden_norm_v421 import (
    KINDS, normalized_copy, batchnorm_inference, batchnorm_sample_mask, copy_running_stats,
)


@dataclass
class HiddenNormMATD3ConfigV421(MATD3Config):
    hidden_norm: str = 'none'
    experiment_version: str = 'V421_HIDDEN_NORM_1'


class NormAwareSharedCriticV421(_TwinCentralizedCritic):
    def __init__(self, reference, kind):
        nn.Module.__init__(self)
        self.num_agents = reference.num_agents
        self.q_in_dim = reference.q_in_dim
        self.share_critic = reference.share_critic
        self.q1 = normalized_copy(reference.q1, kind)
        self.q2 = normalized_copy(reference.q2, kind)

    def q1_forward(self, q_in):
        # Policy-gradient evaluation must not change critic BatchNorm statistics.
        with batchnorm_inference(self.q1):return super().q1_forward(q_in)


class HiddenNormMATD3V421(CanonicalMATD3FP32):
    def __init__(self, config=None, *, device='cpu', **kwargs):
        if config is not None and kwargs:raise ValueError('Pass config or keyword fields')
        cfg = config or HiddenNormMATD3ConfigV421(**kwargs)
        if cfg.hidden_norm not in KINDS:raise ValueError('Unsupported hidden_norm')
        super().__init__(cfg, device=device)
        if cfg.hidden_norm != 'none':
            if not self.share_actor or not self.share_critic:
                raise ValueError('V421 hidden-norm trial currently requires shared actor/critic')
            self.actor.mlp = normalized_copy(self.actor.mlp, cfg.hidden_norm)
            self.critic = NormAwareSharedCriticV421(self.critic, cfg.hidden_norm)
            self.target_actor = copy.deepcopy(self.actor).requires_grad_(False)
            self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
            self._actor_params = tuple(self.actor.parameters())
            self._critic_params = tuple(self.critic.parameters())
            self._target_actor_params = tuple(self.target_actor.parameters())
            self._target_critic_params = tuple(self.target_critic.parameters())
            self.actor_opt = ZeroDriftMaskedAdamFP32(self.actor.parameters(), lr=cfg.actor_lr)
            self.critic_opt = ZeroDriftMaskedAdamFP32(self.critic.parameters(), lr=cfg.critic_lr)
        self.target_actor.eval();self.target_critic.eval()

    def train(self, mode=True):
        super().train(mode)
        self.target_actor.eval();self.target_critic.eval()
        return self

    @torch.no_grad()
    def act(self, obs, **kwargs):
        # A decentralized action cannot depend on which other worlds share a batch.
        with batchnorm_inference(self.actor):return super().act(obs, **kwargs)

    def update(self, batch):
        valid = self.adapter.get_alive_mask(batch['obs'], batch.get('alive_mask'))
        vm = batch.get('valid_mask')
        if vm is not None:valid = valid & vm.reshape(valid.shape[0]).bool().unsqueeze(-1)
        with batchnorm_sample_mask(self.actor, valid.reshape(-1)), \
             batchnorm_sample_mask(self.critic, valid.any(-1)):
            result = super().update(batch)
        if self.update_steps % self.cfg.policy_delay == 0:
            copy_running_stats(self.actor, self.target_actor, valid.any(), tau=self.cfg.tau)
            copy_running_stats(self.critic, self.target_critic, valid.any(), tau=self.cfg.tau)
        return result

    def load(self, path, *, load_optimizers=True):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if load_optimizers:
            saved = checkpoint.get('config', {})
            if saved.get('hidden_norm') != self.cfg.hidden_norm:
                raise ValueError('Checkpoint hidden_norm mismatch; use explicit weights-only transfer')
            if saved.get('experiment_version') != self.cfg.experiment_version:
                raise ValueError('Checkpoint experiment_version mismatch')
            if saved != asdict(self.cfg):
                raise ValueError('Checkpoint V421 training contract mismatch')
        return super().load(path, load_optimizers=load_optimizers)
