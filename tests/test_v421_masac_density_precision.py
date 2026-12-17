"""Reparameterized Gaussian log density must retain the originally sampled noise."""
import math

import torch

from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32


class ForcedActor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mean=torch.nn.Parameter(torch.full((1,1,1),100.))
        self.log_std=torch.nn.Parameter(torch.full((1,1,1),-5.))

    def forward(self,obs):
        shape=(*obs.shape[:2],1)
        return self.mean.expand(shape),self.log_std.expand(shape),None


def test_log_density_and_gradient_do_not_reconstruct_noise_by_subtracting_large_mean(monkeypatch):
    m=CanonicalMASACFP32(num_agents=1,obs_dim=10,cont_dim=1,disc_dim=0,
        hidden_dims=(8,8),device='cpu',xy_geometry='box')
    m.actor=ForcedActor()
    monkeypatch.setattr(torch,'randn_like',lambda x:torch.full_like(x,.5))
    obs=torch.zeros(2,1,10);obs[...,9]=1
    _,logp,*_=m._sample_policy(obs,torch.ones(2,1,dtype=torch.bool))
    u=m.actor.mean+m.actor.log_std.exp()*.5
    log_jacobian=2*(math.log(2)-u-torch.nn.functional.softplus(-2*u))
    gaussian=logp+log_jacobian.squeeze(-1)
    expected=-.5*(.5**2-10+math.log(2*math.pi))
    torch.testing.assert_close(gaussian,torch.full_like(gaussian,expected),rtol=0,atol=2e-5)
    gradient=torch.autograd.grad(gaussian.mean(),m.actor.log_std)[0]
    torch.testing.assert_close(gradient,torch.full_like(gradient,-1.),rtol=0,atol=2e-6)
