"""Initial naive BatchNorm insertion, retained only for the RED experiment."""
import copy
from collections import OrderedDict
import torch
from torch import nn
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32


class ActiveBatchNorm1d(nn.BatchNorm1d):
    valid_rows = None


class BatchNormMATD3Trial(CanonicalMATD3FP32):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.share_actor or self.cfg.actor_feature_norm:
            raise ValueError('BatchNorm trial requires shared actor without unit feature norm')
        layers=list(self.actor.mlp.net.named_children())
        bn=ActiveBatchNorm1d(layers[-1][1].in_features,eps=1e-5,momentum=.1,
                             affine=True,track_running_stats=True).to(self.device)
        self.actor.mlp.net=nn.Sequential(OrderedDict(layers[:-1]+[('batch_norm',bn)]+layers[-1:]))
        self.target_actor=copy.deepcopy(self.actor)
        self.target_actor.requires_grad_(False)
        self.actor_opt=ZeroDriftMaskedAdamFP32(self.actor.parameters(),
            lr=float(self.cfg.actor_lr),num_agents=0)
        self._actor_params=tuple(self.actor.parameters())
        self._target_actor_params=tuple(self.target_actor.parameters())

    @property
    def actor_bn(self):
        return self.actor.mlp.net.batch_norm

    @property
    def target_actor_bn(self):
        return self.target_actor.mlp.net.batch_norm

    def save(self,*args,**kwargs):
        raise RuntimeError('BatchNorm audit-only trial has no production checkpoint contract')

    def load(self,*args,**kwargs):
        raise RuntimeError('BatchNorm audit-only trial has no production checkpoint contract')
