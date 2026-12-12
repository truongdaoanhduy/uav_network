"""Optional pre-tanh L2 regularization: RED/GREEN conservative MATD3 ablation contract."""
import pytest
import torch
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32

def agent(weight,shared=True):
    torch.manual_seed(17)
    return CanonicalMATD3FP32(num_agents=2,obs_dim=16,cont_dim=4,disc_dim=8,
      hidden_dims=(32,32),share_param=shared,device='cpu',
      alive_obs_idx=0,power_cap_w=.1,p_min_w=.025,p_max_w=.1,
      policy_delay=1,pre_tanh_l2_weight=weight)

def batch():
    torch.manual_seed(5)
    obs=torch.randn(12,2,16).clamp(-1,1)
    nxt=obs+torch.randn_like(obs)*.02
    obs[...,0]=1;nxt[...,0]=1;obs[...,-8:]=1;nxt[...,-8:]=1
    return dict(obs=obs,next_obs=nxt,act_cont=torch.rand(12,2,4)*2-1,
      act_disc=torch.zeros(12,2,dtype=torch.uint8),reward=torch.randn(12),
      terminated=torch.zeros(12),truncated=torch.zeros(12),valid_mask=torch.ones(12,dtype=torch.bool))

@pytest.mark.parametrize('shared',[True,False])
def test_raw_logits_return_matches_actor_continuous_tanh_without_any_clamp(shared):
    a=agent(.1,shared)
    b=batch()
    cont,disc,raw=a.actor(b['obs'],return_pre_tanh=True)
    assert raw.shape==cont.shape==(12,2,4)
    assert torch.equal(torch.tanh(raw),cont)
    assert disc.shape==(12,2,8)


def test_positive_penalty_adds_exact_expected_l2_without_affecting_critic_target():
    a=agent(0)
    b=agent(.1)
    samples=batch()
    with torch.no_grad():
        _,_,z=b.actor(samples['obs'],return_pre_tanh=True)
        exact=0.1*z.square().mean()
    torch.manual_seed(99)
    v0=a.update(samples)
    torch.manual_seed(99)
    v1=b.update(samples)
    assert torch.allclose(v0['critic_loss'],v1['critic_loss'],atol=1e-6)
    assert torch.allclose(v1['actor_loss']-v0['actor_loss'],exact,rtol=1e-3,atol=1e-5)
    assert any(not torch.equal(x,y) for x,y in zip(a.actor.parameters(),b.actor.parameters()))


def test_negative_regularization_coefficient_is_rejected():
    with pytest.raises(ValueError):agent(-.1)

