"""Adam with independent per-coordinate clocks for vector temperatures.

A zero gradient alone does not freeze Adam's momentum or bias correction.
Availability masks freeze the parameter, both moments, and its own clock.
"""
from __future__ import annotations
import torch

class MaskedAdamV383(torch.optim.Optimizer):
    def __init__(self,params,lr=3e-4,betas=(.9,.999),eps=1e-8):
        super().__init__(params,dict(lr=lr,betas=betas,eps=eps))
        self.masks={}

    def set_masks(self,masks):
        params=[p for g in self.param_groups for p in g['params']]
        if len(masks)!=len(params):raise ValueError('One Adam availability mask per parameter required')
        self.masks={id(p):torch.as_tensor(m,dtype=torch.bool,device=p.device) for p,m in zip(params,masks)}
        if any(self.masks[id(p)].shape!=p.shape for p in params):raise ValueError('Adam mask shape mismatch')

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():loss=closure()
        for group in self.param_groups:
            beta1,beta2=group['betas']
            for p in group['params']:
                if p.grad is None:continue
                mask=self.masks.get(id(p),torch.ones_like(p,dtype=torch.bool))
                if not bool(mask.any()):continue
                g=p.grad
                if g.is_sparse:raise RuntimeError('Masked Adam does not support sparse gradients')
                state=self.state[p]
                if not state:
                    state.update(step=torch.zeros_like(p,dtype=torch.int64),
                        exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
                # Old Adam checkpoints had one common clock per vector.
                if state['step'].shape!=p.shape:
                    state['step']=torch.full_like(p,int(state['step'].item()),dtype=torch.int64)
                state['step'].add_(mask.to(torch.int64))
                m,v=state['exp_avg'],state['exp_avg_sq']
                m.copy_(torch.where(mask,beta1*m+(1-beta1)*g,m))
                v.copy_(torch.where(mask,beta2*v+(1-beta2)*g.square(),v))
                step=state['step'].clamp_min(1).to(torch.float64)
                c1=(1-torch.pow(beta1,step)).to(p.dtype)
                c2=(1-torch.pow(beta2,step)).to(p.dtype)
                delta=(group['lr']/c1)*m/(v.sqrt()/c2.sqrt()+group['eps'])
                p.sub_(torch.where(mask,delta,torch.zeros_like(delta)))
        return loss
