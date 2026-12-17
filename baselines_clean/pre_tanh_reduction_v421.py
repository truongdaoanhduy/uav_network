"""Separate, owner-selected V421 agent-mean versus team-mean penalty study."""
from dataclasses import dataclass
import torch
from baselines_clean.matd3_hidden_norm_v421 import HiddenNormMATD3ConfigV421,HiddenNormMATD3V421

REDUCTIONS=('agent_mean','team_mean')
VERSIONS=('V421_PRE_TANH_REDUCTION_1','V421_PRE_TANH_REDUCTION_CLOSED_CONTACT_1')


def reduce_penalty_v421(penalty,valid,mode):
    if mode not in REDUCTIONS:raise ValueError('Unknown pre_tanh_reduction')
    if mode=='agent_mean':return penalty
    if valid.ndim!=2 or valid.dtype!=torch.bool:raise ValueError('Expected bool batch/agent validity')
    agents=valid.to(torch.float32).sum()
    teams=valid.any(-1).to(torch.float32).sum().clamp_min(1.)
    return penalty*(agents/teams)


@dataclass
class PreTanhReductionConfigV421(HiddenNormMATD3ConfigV421):
    pre_tanh_reduction: str = 'agent_mean'
    experiment_version: str = 'V421_PRE_TANH_REDUCTION_1'


class PreTanhReductionMATD3V421(HiddenNormMATD3V421):
    def __init__(self,config=None,*,device='cpu',**kwargs):
        if config is not None and kwargs:raise ValueError('Pass config or keyword fields')
        cfg=config or PreTanhReductionConfigV421(**kwargs)
        if cfg.pre_tanh_reduction not in REDUCTIONS:raise ValueError('Unknown pre_tanh_reduction')
        if cfg.experiment_version not in VERSIONS:raise ValueError('Wrong reduction experiment_version')
        super().__init__(cfg,device=device)
        if not self.share_actor or not self.share_critic or cfg.counterfactual_actor:
            raise ValueError('Reduction experiment requires joint shared actor/critic')

    def _reduce_pre_tanh_penalty_v421(self,penalty,valid):
        return reduce_penalty_v421(penalty,valid,self.cfg.pre_tanh_reduction)
