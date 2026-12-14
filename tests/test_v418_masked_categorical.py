"""Invalid categorical routes must have exactly zero probability and gradient."""
import pytest
import torch
from torch import nn
from baselines_clean.matd3_components_v414 import masked_st_gumbel_softmax
from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32

@pytest.fixture(params=['cpu','cuda:0'])
def device(request):
    if request.param.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('requires Vast CUDA')
    return request.param

@pytest.mark.parametrize('noise',[False,True])
def test_extreme_valid_score_cannot_select_invalid_route(device,noise):
    logits=torch.zeros(3,8,device=device,requires_grad=True)
    with torch.no_grad():logits[:,0]=-1e10
    valid=torch.zeros_like(logits,dtype=torch.bool);valid[:,0]=True
    y,idx=masked_st_gumbel_softmax(logits,valid,add_gumbel_noise=noise)
    assert torch.equal(idx,torch.zeros_like(idx))
    torch.testing.assert_close(y[:,0],torch.ones(3,device=device))
    y[:,0].sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad,torch.zeros_like(logits.grad))

class FixedActor(nn.Module):
    def __init__(self,device):
        super().__init__()
        self.logits=nn.Parameter(torch.tensor([-1e10]*2+[0.]*6,device=device))
    def forward(self,obs):
        z=obs.new_zeros((*obs.shape[:-1],5))
        return z,z,self.logits.expand(*obs.shape[:-1],8)

def test_masac_masked_entropy_and_gradients_stay_finite(device):
    model=CanonicalMASACFP32(device=device,num_agents=1,obs_dim=91,cont_dim=5,
        disc_dim=8,hidden_dims=(8,8),share_param=True)
    model.actor=FixedActor(device)
    obs=torch.zeros(2,1,91,device=device);obs[...,9]=1.
    mask=torch.zeros(2,1,8,dtype=torch.bool,device=device);mask[...,:2]=True
    result=model._sample_policy(obs,torch.ones(2,1,dtype=torch.bool,device=device),
        valid_disc_mask=mask,deterministic=True)
    log_pi=result[4];idx=result[3]
    assert mask.gather(-1,idx.unsqueeze(-1)).all()
    torch.testing.assert_close(log_pi,torch.full_like(log_pi,-torch.log(torch.tensor(2.)).item()))
    log_pi.sum().backward()
    assert torch.isfinite(model.actor.logits.grad).all()
    assert (model.actor.logits.grad[2:]==0.).all()
