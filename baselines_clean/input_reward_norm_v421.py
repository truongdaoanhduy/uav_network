"""Optional V421 raw-replay normalization; disabled unless explicitly selected."""
from dataclasses import dataclass

import torch

from baselines_clean.matd3_hidden_norm_v421 import HiddenNormMATD3V421, HiddenNormMATD3ConfigV421
from baselines_clean.normalization_fp32 import EmpiricalObsNormalizerFP32, ReturnScaledRewardNormalizerFP32


@dataclass
class InputRewardNormConfigV421(HiddenNormMATD3ConfigV421):
    obs_normalization: bool = False
    reward_normalization: bool = False
    normalizer_num_envs: int = 1024
    experiment_version: str = 'V421_INPUT_REWARD_NORM_1'


class InputRewardNormMATD3V421(HiddenNormMATD3V421):
    def __init__(self, config=None, *, device='cpu', **kwargs):
        if config is not None and kwargs:raise ValueError('Pass config or keyword fields')
        cfg=config or InputRewardNormConfigV421(**kwargs)
        if type(cfg.obs_normalization) is not bool or type(cfg.reward_normalization) is not bool:
            raise ValueError('Normalization switches must be boolean')
        if type(cfg.normalizer_num_envs) is not int or cfg.normalizer_num_envs<1:
            raise ValueError('normalizer_num_envs must be a positive integer')
        super().__init__(cfg,device=device)
        if cfg.obs_normalization:
            excluded=[] if cfg.alive_obs_idx is None else [cfg.alive_obs_idx]
            excluded+=list(range(cfg.obs_dim-cfg.disc_dim,cfg.obs_dim))
            self.obs_norm=EmpiricalObsNormalizerFP32(cfg.obs_dim,
                exclude_indices=sorted(set(excluded)),device=device)
        if cfg.reward_normalization:
            self.rew_norm=ReturnScaledRewardNormalizerFP32(cfg.normalizer_num_envs,
                gamma=cfg.gamma,device=device)

    @torch.no_grad()
    def update_normalizers(self, obs, reward, done):
        """Call once per real rollout transition, never once per replay update."""
        if hasattr(self,'obs_norm'):
            self.obs_norm.update(obs,mask=self.adapter.get_alive_mask(obs))
        if hasattr(self,'rew_norm'):self.rew_norm.update(reward,done)

    @torch.no_grad()
    def act(self,obs,**kwargs):
        if hasattr(self,'obs_norm'):obs=self.obs_norm.normalize(obs)
        return super().act(obs,**kwargs)

    def update(self,batch):
        transformed=dict(batch)
        if hasattr(self,'obs_norm'):
            transformed['obs']=self.obs_norm.normalize(batch['obs'])
            transformed['next_obs']=self.obs_norm.normalize(batch['next_obs'])
        if hasattr(self,'rew_norm'):transformed['reward']=self.rew_norm.scale(batch['reward'])
        return super().update(transformed)
