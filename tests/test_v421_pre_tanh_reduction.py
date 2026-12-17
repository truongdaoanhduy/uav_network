"""Owner-selected penalty reduction: preserve baseline and isolate the new contract."""
import copy
import pytest
import torch
from baselines_clean.matd3_hidden_norm_v421 import HiddenNormMATD3V421
from baselines_clean.pre_tanh_regularization_v420 import masked_pre_tanh_penalty


def build(mode,**extra):
    from baselines_clean.pre_tanh_reduction_v421 import PreTanhReductionMATD3V421
    return PreTanhReductionMATD3V421(num_agents=2,obs_dim=12,cont_dim=2,disc_dim=0,
        hidden_dims=(8,8),policy_delay=1,pre_tanh_reg=.001,hidden_norm='none',
        pre_tanh_reduction=mode,device='cpu',**extra)


def data():
    obs=torch.randn(8,2,12);obs[...,9]=1
    return dict(obs=obs,next_obs=obs.clone(),act_cont=torch.zeros(8,2,2),
        reward=torch.randn(8),terminated=torch.zeros(8),truncated=torch.zeros(8))


def same(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:assert a==b


def test_agent_mean_preserves_exact_baseline_update_and_optimizer_state():
    torch.manual_seed(44)
    baseline=HiddenNormMATD3V421(num_agents=2,obs_dim=12,cont_dim=2,disc_dim=0,
        hidden_dims=(8,8),policy_delay=1,pre_tanh_reg=.001,hidden_norm='none',device='cpu')
    torch.manual_seed(44);candidate=build('agent_mean')
    same(baseline.state_dict(),candidate.state_dict())
    for _ in range(3):
        batch=data();rng=torch.get_rng_state()
        a=baseline.update(batch);torch.set_rng_state(rng);b=candidate.update(batch)
        same(baseline.state_dict(),candidate.state_dict())
        same(baseline.actor_opt.state_dict(),candidate.actor_opt.state_dict())
        same(baseline.critic_opt.state_dict(),candidate.critic_opt.state_dict())
        assert torch.equal(a['actor_pre_tanh_penalty'],b['actor_pre_tanh_penalty'])


@pytest.mark.parametrize('mask',[
    [[True]*6]*3,[[True,False,True,False,False,False],[False]*6,[True]*6],[[False]*6]*3])
def test_team_mean_value_and_gradient_match_direct_formula_with_dead_or_invalid_rows(mask):
    from baselines_clean.pre_tanh_reduction_v421 import reduce_penalty_v421
    valid=torch.tensor(mask);x=torch.full((3,6,5),2.,requires_grad=True)
    learned=torch.ones(5)
    original=masked_pre_tanh_penalty(x,valid,learned,share_actor=True)
    assert reduce_penalty_v421(original,valid,'agent_mean') is original
    actual=reduce_penalty_v421(original,valid,'team_mean')
    expected=(torch.where(valid[...,None],x,0.).square().sum(-1)/5).sum()/valid.any(-1).float().sum().clamp_min(1)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    ga=torch.autograd.grad(actual,x,retain_graph=True)[0]
    ge=torch.autograd.grad(expected,x)[0]
    torch.testing.assert_close(ga,ge,atol=1e-6,rtol=1e-6)
    if valid.all():torch.testing.assert_close(actual,original*6)
    assert not ga[~valid].any()


def test_checkpoint_preserves_reduction_and_rejects_cross_formula_before_mutation(tmp_path):
    a=build('team_mean');a.update(data());path=tmp_path/'team.pt';a.save(path)
    b=build('team_mean');b.load(path)
    batch=data();rng=torch.get_rng_state();a.update(batch)
    torch.set_rng_state(rng);b.update(batch)
    same(a.state_dict(),b.state_dict());same(a.actor_opt.state_dict(),b.actor_opt.state_dict())
    other=build('agent_mean');before=copy.deepcopy(other.state_dict())
    with pytest.raises(ValueError,match='contract'):other.load(path)
    same(before,other.state_dict())


@pytest.mark.parametrize('mode',['wrong','',None])
def test_unknown_reduction_rejected(mode):
    with pytest.raises(ValueError,match='reduction'):build(mode)


@pytest.mark.parametrize('extra',[{'share_param':False},{'counterfactual_actor':True}])
def test_experiment_rejects_other_actor_loss_conventions(extra):
    with pytest.raises(ValueError,match='joint shared'):build('team_mean',**extra)
