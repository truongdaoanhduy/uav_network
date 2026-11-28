"""Opt-in V149 masked per-agent Adam without changing vector-shaped log_alpha.
Each coordinate owns independent (step,exp_avg,exp_avg_sq), even during absent-agent batches.
PyTorch Optimizer-compatible state_dict and param_groups preserve P02 optimizer serialization.
"""
from __future__ import annotations
import torch

class PerCoordinateAdam(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-4, betas=(0.9,0.999), eps=1e-8):
        if not (lr>0 and eps>0 and 0<=betas[0]<1 and 0<=betas[1]<1):
            raise ValueError("Invalid Adam hyperparameters")
        super().__init__(params,dict(lr=float(lr),betas=tuple(betas),eps=float(eps)))
        params0=[p for g in self.param_groups for p in g["params"]]
        if len(params0)!=1 or params0[0].ndim!=1:
            raise ValueError("Exactly one log_alpha vector parameter required")

    @torch.no_grad()
    def step(self,closure=None,*,alive_mask=None):
        if closure is not None or alive_mask is None:
            raise ValueError("PerCoordinateAdam requires explicit alive_mask, no closure")
        group=self.param_groups[0]
        p=group["params"][0]
        mask=torch.as_tensor(alive_mask,device=p.device,dtype=torch.bool)
        if mask.shape!=p.shape:raise ValueError("Invalid alive mask shape")
        if p.grad is None:return None
        if p.grad.shape!=p.shape:raise ValueError("Invalid log-alpha gradient shape")
        if not bool(torch.isfinite(p.grad[mask]).all().item()):
            raise FloatingPointError("Nonfinite active log_alpha gradient")
        state=self.state[p]
        if not state:
            state["step_per_agent"]=torch.zeros_like(p,dtype=torch.int64)
            state["exp_avg"]=torch.zeros_like(p)
            state["exp_avg_sq"]=torch.zeros_like(p)
        t=state["step_per_agent"];m=state["exp_avg"];v=state["exp_avg_sq"]
        beta1,beta2=group["betas"]
        m.copy_(torch.where(mask,m*beta1+(1.-beta1)*p.grad,m))
        v.copy_(torch.where(mask,v*beta2+(1.-beta2)*p.grad.square(),v))
        t.add_(mask.to(t.dtype))
        safe=t.clamp_min(1).to(dtype=p.dtype)
        bc1=1.0-torch.pow(torch.as_tensor(beta1,device=p.device,dtype=p.dtype),safe)
        bc2=1.0-torch.pow(torch.as_tensor(beta2,device=p.device,dtype=p.dtype),safe)
        delta=group["lr"]*(m/bc1)/((v/bc2).sqrt()+group["eps"])
        p.add_(-torch.where(mask,delta,torch.zeros_like(delta)))
        return None
