"""Audit-only MATD3 BatchNorm trial requested by the user.

One affine BatchNorm1d is placed after the last hidden ReLU and before the
shared continuous/discrete output layer. Only alive, valid replay rows update
batch statistics. Acting and targets use evaluation statistics; target
running buffers are copied exactly on delayed actor updates (SB3 TD3 policy).

This intentionally does not claim a zero-sync path, independent-actor support,
or a production checkpoint format. Defaults in the production learner stay
unchanged. The normalization policy is recorded explicitly by the V397 probe.
"""
import copy
from collections import OrderedDict
import torch
from torch import nn
from torch.nn import functional as F
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32


class ActiveBatchNorm1d(nn.BatchNorm1d):
    valid_rows = None

    def forward(self, features):
        if not self.training:
            return super().forward(features)
        mask=self.valid_rows
        if mask is None:
            mask=torch.ones(features.shape[0],dtype=torch.bool,device=features.device)
        if mask.shape != features.shape[:1]:
            raise ValueError('BatchNorm active-row mask does not match flattened shared actor')
        selected=features[mask]
        # This audit path uses boolean indexing and a host shape decision.
        # A singleton cannot supply an unbiased running variance.
        if selected.shape[0]>=2:
            normalized=super().forward(selected)
        else:
            normalized=F.batch_norm(selected,self.running_mean,self.running_var,
                self.weight,self.bias,training=False,momentum=0.,eps=self.eps)
        result=torch.zeros_like(features)
        result[mask]=normalized
        return result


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
        self.actor.eval()
        self.target_actor.eval()

    @property
    def actor_bn(self):
        return self.actor.mlp.net.batch_norm

    @property
    def target_actor_bn(self):
        return self.target_actor.mlp.net.batch_norm

    def train(self,mode=True):
        super().train(mode)
        # Update() is the only place where replay BN statistics may change.
        self.actor.eval()
        self.target_actor.eval()
        return self

    @torch.no_grad()
    def act(self,*args,**kwargs):
        previous=self.actor.training
        self.actor.eval()
        try:
            return super().act(*args,**kwargs)
        finally:
            self.actor.train(previous)

    def update(self,batch):
        alive=self.adapter.get_alive_mask(batch['obs'],batch.get('alive_mask'))
        valid=batch.get('valid_mask')
        if valid is not None:
            alive=alive & valid.bool().unsqueeze(-1)
        self.actor_bn.valid_rows=alive.reshape(-1)
        self.actor.train()
        self.target_actor.eval()
        try:
            result=super().update(batch)
            if self.update_steps % int(self.cfg.policy_delay)==0:
                with torch.no_grad():
                    for name in ('running_mean','running_var','num_batches_tracked'):
                        getattr(self.target_actor_bn,name).copy_(getattr(self.actor_bn,name))
            return result
        finally:
            self.actor_bn.valid_rows=None
            self.actor.eval()
            self.target_actor.eval()

    def save(self,*args,**kwargs):
        raise RuntimeError('BatchNorm audit-only trial has no production checkpoint contract')

    def load(self,*args,**kwargs):
        raise RuntimeError('BatchNorm audit-only trial has no production checkpoint contract')
