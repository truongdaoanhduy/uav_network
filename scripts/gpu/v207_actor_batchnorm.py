"""V207 actor-only BatchNorm experimental ablation (NOT a vanilla baseline).

Actor: Linear -> BatchNorm1d -> ReLU on hidden layers; final Linear -> tanh
remains in MATD3/MASAC policy. Critic and Bellman/actor losses are unchanged.

Correct off-policy BN handling:
- During acting, use .eval() running statistics, NEVER update them from GPU
  environment observations or single-world validation.
- During gradient training, use .train() only on online actor; targets .eval().
- After actor parameter Polyak EMA, copy BN running-stat buffers to TD3 target.
- The standard V199 BMM kernel still handles all (BN-free) six critics. Actor
  BN forwards are six sequential modules, potentially slower than vanilla.
"""
from __future__ import annotations
from copy import deepcopy
import torch
from torch import nn
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3,IndependentBMMMASAC
from scripts.gpu.v200_shared_bmm_vanilla import SharedActorBMMVanillaMATD3,SharedActorBMMVanillaMASAC


def bn_actor_mlp(in_dim:int,hidden_sizes,out_dim:int):
    layers=[];prev=in_dim
    for width in hidden_sizes:
        n=int(width)
        layers.extend((nn.Linear(prev,n),nn.BatchNorm1d(n),nn.ReLU()))
        prev=n
    layers.append(nn.Linear(prev,out_dim))
    return nn.Sequential(*layers)


class _BNActorMixin:
    v207_actor_batchnorm=True

    def __init__(self,config,observation_dim:int,state_dim:int,device='cpu'):
        super().__init__(config,observation_dim,state_dim,device)
        hp=getattr(config,self.algorithm)
        shared=bool(getattr(self,'shared_actor',False))
        output_dim=2 if self.algorithm=='matd3' else 4
        if shared:
            m=bn_actor_mlp(self.obs_dim,hp.hidden_sizes,output_dim).to(self.device)
            self.actors=nn.ModuleList([m]*self.num_uavs)
            self.actor_opts=[torch.optim.Adam(m.parameters(),lr=hp.learning_rate)]
        else:
            self.actors=nn.ModuleList([
                bn_actor_mlp(self.obs_dim,hp.hidden_sizes,output_dim)
                for _ in range(self.num_uavs)]).to(self.device)
            self.actor_opts=[torch.optim.Adam(a.parameters(),lr=hp.learning_rate) for a in self.actors]
        if self.algorithm=='matd3':
            self.target_actors=deepcopy(self.actors).requires_grad_(False).eval()
        self.actors.eval()
        assert all(isinstance(self.actors[i][1],nn.BatchNorm1d) for i in range(self.num_uavs))
        assert all(not isinstance(layer,nn.BatchNorm1d) for c in self.critics_q1 for layer in c)

    def act_batch(self,observations,deterministic=False,step=0,*,return_tensors=False):
        self.actors.eval()  # Prevent on-policy obs from altering off-policy running stats.
        return super().act_batch(observations,deterministic=deterministic,step=step,
                                 return_tensors=return_tensors)

    def update(self,batch):
        self.actors.train()
        if self.algorithm=='matd3':self.target_actors.eval()
        try:
            result=super().update(batch)
            if self.algorithm=='matd3':
                # The frozen Polyak code updates parameters but NOT buffers.
                # Copy running stats after each update to prevent stale target BN.
                with torch.no_grad():
                    for online,target in zip(self.actors,self.target_actors):
                        for src,dst in zip(online.modules(),target.modules()):
                            if isinstance(src,nn.BatchNorm1d):
                                assert isinstance(dst,nn.BatchNorm1d)
                                dst.running_mean.copy_(src.running_mean)
                                dst.running_var.copy_(src.running_var)
                                dst.num_batches_tracked.copy_(src.num_batches_tracked)
            return result
        finally:
            self.actors.eval()
            if self.algorithm=='matd3':self.target_actors.eval()


class BNIndependentMATD3(_BNActorMixin,IndependentBMMMATD3):
    pass


class BNIndependentMASAC(_BNActorMixin,IndependentBMMMASAC):
    pass


class BNSharedMATD3(_BNActorMixin,SharedActorBMMVanillaMATD3):
    pass


class BNSharedMASAC(_BNActorMixin,SharedActorBMMVanillaMASAC):
    pass


def select_bn_learner(args):
    if args.algorithm not in ('matd3','masac'):
        raise ValueError('V207 only MATD3/MASAC 2 XY actor actions')
    if args.share_actor_parameters:
        return BNSharedMATD3 if args.algorithm=='matd3' else BNSharedMASAC
    if not args.independent_bmm:
        raise ValueError('V207 independent BN requires independent BMM enabled')
    return BNIndependentMATD3 if args.algorithm=='matd3' else BNIndependentMASAC
