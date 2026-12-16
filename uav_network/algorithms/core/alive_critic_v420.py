"""Masked regression and exact retirement of independent critic optimizers."""
from functools import wraps
import torch
from torch.nn import functional as F


def masked_critic_update(method):
    @wraps(method)
    def run(self,batch,*args,**kwargs):
        alive=torch.as_tensor(batch['observation'],device=self.device)[...,9]>.5
        if not bool(alive.any()):return {}
        frozen=[]
        if not self.share_critic_parameters:
            for i,critic in enumerate(self.critics):
                if not bool(alive[:,i].any()):
                    frozen.append((critic,critic.training,[(p,p.requires_grad) for p in critic.parameters()]))
                    critic.requires_grad_(False);critic.eval()
        try:return method(self,batch,*args,**kwargs)
        finally:
            for critic,training,params in frozen:
                critic.train(training)
                for p,flag in params:p.requires_grad_(flag)
    return run


def masked_twin_loss(q1,q2,target,alive,shared,huber_delta,scale=1.):
    def error(q):
        return (F.huber_loss(q,target,delta=huber_delta,reduction='none')
                if huber_delta>0 else (q-target).square())
    weights=(alive.any(-1) if shared else alive).to(q1.dtype)
    if shared and q1.ndim>1:weights=weights[:,None]
    errors=(error(q1)+error(q2))*weights
    return scale*(errors.sum()/weights.sum().clamp_min(1) if shared
                  else (errors.sum(0)/weights.sum(0).clamp_min(1)).sum())


@torch.no_grad()
def polyak_modules(targets,sources,tau,*,active=None,shared=False,buffers=False):
    for i,(target,source) in enumerate(zip(targets,sources)):
        if active is not None and not shared and not bool(active[i]):continue
        for dst,src in zip(target.parameters(),source.parameters()):dst.lerp_(src,tau)
        if buffers:
            for dst,src in zip(target.buffers(),source.buffers()):
                if dst.dtype.is_floating_point:dst.lerp_(src,tau)
                else:dst.copy_(src)
