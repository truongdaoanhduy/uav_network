"""Controlled hidden-normalization experiments retain the existing action map."""
import copy

import pytest
import torch

from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
from baselines_clean.matd3_hidden_norm_v421 import HiddenNormMATD3V421
from baselines_clean.hidden_norm_v421 import MaskedBatchNorm1dV421


def model(kind='none', **kwargs):
    return HiddenNormMATD3V421(num_agents=2, obs_dim=12, cont_dim=2, disc_dim=0,
        hidden_dims=(8, 8), hidden_norm=kind, device='cpu', **kwargs)


def batch(size=8):
    obs=torch.randn(size, 2, 12);obs[...,9]=1
    return dict(obs=obs,next_obs=obs.clone(),act_cont=torch.zeros(size,2,2),
        reward=torch.randn(size),terminated=torch.zeros(size),truncated=torch.zeros(size))


def test_no_norm_preserves_exact_reference_initialization_and_actions():
    torch.manual_seed(44)
    reference=CanonicalMATD3FP32(num_agents=2,obs_dim=12,cont_dim=2,disc_dim=0,
        hidden_dims=(8,8),device='cpu')
    torch.manual_seed(44)
    candidate=model()
    for key,value in reference.state_dict().items():
        assert torch.equal(value,candidate.state_dict()[key]),key
    obs=batch()['obs']
    assert torch.equal(reference.act(obs,explore=False)[0],candidate.act(obs,explore=False)[0])


@pytest.mark.parametrize('kind',['batchnorm','layernorm','rmsnorm'])
def test_two_normalized_hidden_layers_keep_relu_and_final_linear(kind):
    m=model(kind)
    layers=list(m.actor.mlp.net)
    assert len(layers)==7
    assert all(isinstance(layers[i],torch.nn.Linear) for i in (0,3,6))
    assert all(isinstance(layers[i],torch.nn.ReLU) for i in (2,5))
    obs=batch()['obs']
    raw,_,pre=m.actor(obs,return_preactivation=True)
    torch.testing.assert_close(raw,torch.tanh(pre))
    assert m.adapter.project_xy


def test_batchnorm_rollout_is_batch_independent_and_read_only():
    m=model('batchnorm',policy_delay=1)
    m.update(batch())
    before=copy.deepcopy(m.actor.state_dict())
    obs=batch()['obs']
    alone=m.act(obs[:1],explore=False)[0]
    together=m.act(obs,explore=False)[0][:1]
    torch.testing.assert_close(alone,together,rtol=1e-6,atol=1e-7)
    for key,value in before.items():assert torch.equal(value,m.actor.state_dict()[key]),key


def test_target_batchnorm_stats_follow_online_stats_on_delayed_update():
    m=model('batchnorm',policy_delay=2)
    m.update(batch())
    assert not any(v.any() for k,v in m.target_actor.state_dict().items() if 'running_mean' in k)
    m.update(batch())
    for online,target in [(m.actor,m.target_actor),(m.critic,m.target_critic)]:
        stats={k:v for k,v in online.named_buffers() if 'running_' in k or 'num_batches' in k}
        assert stats
        for key,value in stats.items():assert torch.equal(value,dict(target.named_buffers())[key]),key
    assert not m.target_actor.training and not m.target_critic.training
    m.train()
    assert not m.target_actor.training and not m.target_critic.training


@pytest.mark.parametrize('kind',['none','batchnorm','layernorm','rmsnorm'])
def test_invalid_replay_batch_cannot_drift_parameters_or_norm_stats(kind):
    m=model(kind,policy_delay=1)
    m.update(batch())
    before=copy.deepcopy(m.state_dict())
    data=batch();data['valid_mask']=torch.zeros(8,dtype=torch.bool)
    m.update(data)
    for key,value in before.items():assert torch.equal(value,m.state_dict()[key]),key


@pytest.mark.parametrize('kind',['batchnorm','layernorm','rmsnorm'])
def test_norm_checkpoint_continues_exact_update_and_rejects_changed_architecture(tmp_path,kind):
    m=model(kind,policy_delay=1)
    m.update(batch())
    path=tmp_path/'norm.pt';m.save(path)
    restored=model(kind,policy_delay=1);restored.load(path)
    data=batch();state=torch.get_rng_state()
    m.update(data)
    torch.set_rng_state(state);restored.update(data)
    for key,value in m.state_dict().items():assert torch.equal(value,restored.state_dict()[key]),key
    with pytest.raises(ValueError,match='hidden_norm'):
        model('none',policy_delay=1).load(path)


def test_normalization_alone_cannot_restore_radial_projection_gradient():
    m=model('layernorm')
    raw=torch.full((1,2,2),2.,requires_grad=True)
    action=m.adapter.apply_continuous(torch.tanh(raw),torch.ones(1,2,dtype=torch.bool))
    gradient=torch.autograd.grad(action.norm(dim=-1).sum(),raw)[0]
    assert gradient.abs().max()<1e-7


def test_masked_batchnorm_matches_pytorch_on_valid_rows():
    candidate=MaskedBatchNorm1dV421(3)
    reference=torch.nn.BatchNorm1d(3,eps=1e-5,momentum=.1)
    for _ in range(2):
        x=torch.randn(6,3,requires_grad=True)
        mask=torch.tensor([True,False,True,True,False,True])
        candidate.sample_mask=mask
        actual=candidate(x)
        expected=reference(x[mask])
        torch.testing.assert_close(actual[mask],expected,rtol=2e-5,atol=2e-6)
        torch.testing.assert_close(candidate.running_mean,reference.running_mean)
        torch.testing.assert_close(candidate.running_var,reference.running_var)
        actual[mask].square().sum().backward()
        assert torch.isfinite(x.grad).all() and not x.grad[~mask].any()


def test_batchnorm_one_valid_sample_is_finite_and_keeps_saved_stats():
    norm=MaskedBatchNorm1dV421(3)
    x=torch.randn(1,3,requires_grad=True)
    norm(x).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert norm.num_batches_tracked==0


def test_hidden_norm_rejects_unsupported_independent_architecture():
    with pytest.raises(ValueError,match='shared actor/critic'):
        model('batchnorm',share_param=False)
