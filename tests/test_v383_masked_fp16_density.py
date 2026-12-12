import torch
import pytest
from uav_network.algorithms.core.models import HybridActor
from uav_network.algorithms.baselines.vanilla_masac import VanillaStochasticHybridActor

@pytest.mark.parametrize('deterministic',[False,True])
def test_hybrid_fp16_masked_log_probabilities_remain_finite_fp32(deterministic):
    a=HybridActor(4,3,[8,8],continuous_dim=2).half()
    with torch.no_grad():
        a.destination.weight.zero_();a.destination.bias.copy_(torch.tensor([60000.,-60000.,0.]))
    mask=torch.tensor([[True,False,True]]).expand(5,-1)
    cont,logp,probs,logs=a.sample(torch.zeros(5,4,dtype=torch.float16),mask=mask,deterministic=deterministic)
    assert logs.dtype==torch.float32
    assert torch.isfinite(logs).all()
    assert torch.isfinite((probs*logs).sum(-1)).all()
    assert (probs[:,1]==0).all()

@pytest.mark.parametrize('deterministic',[False,True])
def test_vanilla_fp16_stochastic_and_deterministic_masked_paths(deterministic):
    a=VanillaStochasticHybridActor(4,2,2,3,hidden_sizes=(8,8),log_std_min=-20.).half()
    obs=torch.zeros(5,2,4,dtype=torch.float16)
    mask=torch.ones(5,2,3,dtype=torch.bool);mask[...,1]=False
    values=a(obs,mask,deterministic=deterministic)
    assert all(torch.isfinite(t).all() for t in values)
    assert values[0].dtype==torch.float32
