import copy
import math
import pytest
import torch
from torch import nn
from uav_baselines import Config,MATD3,MASAC
from uav_baselines.diagnostics import saturation_report
from uav_baselines.masac import squashed_gaussian
from uav_baselines.networks import Actor


def cfg(**kw):
    return Config(**dict(dict(agents=2,obs_dim=3,cont_dim=1,hidden=16),**kw))


def batch(c):
    return dict(obs=torch.randn(8,c.agents,c.obs_dim),next_obs=torch.randn(8,c.agents,c.obs_dim),
                act_cont=torch.zeros(8,c.agents,c.cont_dim),reward=torch.ones(8),
                terminated=torch.zeros(8,dtype=torch.bool),truncated=torch.ones(8,dtype=torch.bool))


def snapshot(m):return {k:v.clone() for k,v in m.state_dict().items()}
def same(a,m):return all(torch.equal(v,m.state_dict()[k]) for k,v in a.items())


def test_sat99_is_not_zero_derivative_and_dead_agents_excluded():
    z=torch.full((3,2,1),math.atanh(.995),requires_grad=True)
    grad=torch.autograd.grad(z.tanh().sum(),z)[0]
    assert (grad>0).all()
    r=saturation_report(z,torch.tensor([[1,0]]*3,dtype=torch.bool))
    assert r['overall']['sat99_pct']==100 and r['overall']['zero_component_gradient_pct']==0
    assert r['overall']['count']==3 and not r['per_agent'][1]['measured']
    exact=saturation_report(torch.full((1,1,1),20.))
    assert exact['overall']['zero_component_gradient_pct']==100


def test_delayed_actor_and_both_target_critics_do_not_drift():
    c=cfg(policy_delay=2);a=MATD3(c);b=batch(c)
    actor=snapshot(a.actor);at=snapshot(a.actor_target);qt=snapshot(a.critic_target)
    first=a.update(b)
    assert not first['actor_updated'] and same(actor,a.actor)
    assert same(at,a.actor_target) and same(qt,a.critic_target)
    second=a.update(b)
    assert second['actor_updated'] and not same(actor,a.actor)
    assert not same(at,a.actor_target) and not same(qt,a.critic_target)


class KnownQ(nn.Module):
    def forward(self,obs,actions):
        # Q0=a0+10*a1; Q1=100*a0+2*a1. Own-action gradient is (1,2), not (101,12).
        v=torch.stack((actions[:,0,0]+10*actions[:,1,0],
                       100*actions[:,0,0]+2*actions[:,1,0]),-1)
        return v,v


def test_matd3_counterfactual_uses_replay_teammates_and_own_q1():
    a=MATD3(cfg());a.critic=KnownQ()
    pi=torch.tensor([[[2.],[3.]]],requires_grad=True)
    replay=torch.tensor([[[7.],[11.]]])
    q=a.counterfactual_q(torch.zeros(1,2,3),replay,pi)
    assert torch.equal(q,torch.tensor([[112.,706.]]))
    g=torch.autograd.grad(q.sum(),pi)[0]
    assert torch.equal(g,torch.tensor([[[1.],[2.]]]))


class TargetQ(nn.Module):
    def __init__(self):super().__init__();self.actions=None
    def forward(self,obs,actions):
        self.actions=actions.clone()
        shape=actions.shape[:2]
        return torch.full(shape,5.),torch.full(shape,3.)


def test_matd3_minimum_smoothing_clip_and_terminated_only():
    c=cfg(gamma=.9,noise_clip=.5);a=MATD3(c)
    for p in a.actor_target.parameters():p.data.zero_()
    target=TargetQ();a.critic_target=target
    nxt=torch.zeros(2,2,3);r=torch.ones(2,2);terminal=torch.tensor([[1,1],[0,0]],dtype=torch.bool)
    y=a.bellman_target(nxt,r,terminal,noise=torch.full((2,2,1),10.))
    assert torch.allclose(y,torch.tensor([[1.,1.],[3.7,3.7]]))
    assert torch.equal(target.actions,torch.full((2,2,1),.5))


def test_sac_stable_log_jacobian_matches_change_of_variables():
    mu=torch.tensor([[[.3,-.2]]]);std=torch.tensor([[[.8,1.2]]])
    a,lp,z=squashed_gaussian(mu,std,deterministic=True)
    expected=(torch.distributions.Normal(mu,std).log_prob(z)-torch.log1p(-a.square())).sum(-1)
    assert torch.allclose(lp,expected,atol=1e-6)
    mu=torch.tensor([[[100.,-100.]]],requires_grad=True)
    _,lp,_=squashed_gaussian(mu,torch.ones_like(mu),deterministic=True)
    assert torch.isfinite(lp).all()
    assert torch.isfinite(torch.autograd.grad(lp.sum(),mu)[0]).all()


def test_masac_entropy_is_per_agent_not_team_sum():
    c=cfg(gamma=.5,alpha_init=1.);a=MASAC(c);a.critic_target=TargetQ()
    def policy(obs,deterministic=False):
        return (torch.zeros(1,2,1),torch.tensor([[-1.,-3.]]),torch.zeros(1,2),
                torch.zeros(1,2),None,None,None)
    a.policy=policy
    y=a.bellman_target(torch.zeros(1,2,3),torch.ones(1,2),torch.zeros(1,2,dtype=torch.bool))
    assert torch.equal(y,torch.tensor([[3.,4.]]))
    assert not hasattr(a,'actor_target')


@pytest.mark.parametrize('cls',[MATD3,MASAC])
@pytest.mark.parametrize('shared',[True,False])
def test_update_and_checkpoint_roundtrip_continuous(cls,shared):
    torch.manual_seed(44);c=cfg(share_actor=shared,share_critic=shared)
    a=cls(c);b=batch(c)
    for _ in range(3):a.update(b)
    saved=copy.deepcopy(a.checkpoint());a.update(b);expected=snapshot(a)
    other=cls(c);other.restore(saved);other.update(b)
    assert same(expected,other)
    wrong=cls(cfg(share_actor=shared,share_critic=shared,reward_scale=.1))
    before=snapshot(wrong)
    with pytest.raises(ValueError):wrong.restore(saved)
    assert same(before,wrong)


@pytest.mark.parametrize('cls',[MATD3,MASAC])
def test_hybrid_route_mask_and_inactive_independent_actor_optimizer(cls):
    c=cfg(obs_dim=6,disc_dim=3,alive_index=0,share_actor=False,share_critic=False)
    a=cls(c);b=batch(c);b['obs'][...,0]=b['next_obs'][...,0]=1
    b['obs'][...,-3:]=b['next_obs'][...,-3:]=torch.tensor([1.,0.,1.])
    b['act_disc']=torch.zeros(8,2,dtype=torch.long)
    for _ in range(4):a.update(b)
    for _ in range(5):
        _,route=a.act(b['obs']);assert not (route==1).any()
    before=snapshot(a.actor.nets[1]);b['obs'][:,1,0]=b['next_obs'][:,1,0]=0
    for _ in range(4):a.update(b)
    assert same(before,a.actor.nets[1])
    _,route=a.act(b['obs']);assert (route[:,1]==0).all()


def test_raw_logit_regularizer_has_gradient_at_numerical_tanh_saturation():
    z=torch.tensor([20.],requires_grad=True)
    assert torch.autograd.grad(z.tanh().sum(),z,retain_graph=True)[0].item()==0
    assert torch.autograd.grad((z.abs()-3).clamp_min(0).square().mean(),z)[0].item()>0


def test_gaussian_scale_matches_upstream_biased_softplus_mapping():
    actor=Actor(cfg(),stochastic=True)
    for p in actor.parameters():p.data.zero_()
    _,std,_=actor(torch.zeros(1,2,3))
    assert torch.allclose(std,torch.ones_like(std),atol=1e-6)
    actor.nets[0].head.bias.data[1]=-100
    _,std,_=actor(torch.zeros(1,2,3))
    assert torch.allclose(std,torch.full_like(std,.01),atol=1e-6)


def test_independent_critic_gradient_not_rescaled_by_other_agent_validity():
    gradients=[]
    for other_valid in (True,False):
        c=cfg(share_critic=False,max_grad_norm=0)
        a=MATD3(c)
        for p in a.critic.parameters():p.data.zero_()
        valid=torch.ones(2,2,dtype=torch.bool)
        valid[1,1]=other_valid
        a.critic_step(torch.zeros(2,2,3),torch.zeros(2,2,1),torch.ones(2,2),valid)
        gradients.append(a.critic.q1[0].head.bias.grad.clone())
    assert torch.equal(gradients[0],gradients[1])
    assert torch.equal(gradients[0],torch.tensor([-2.]))


def test_independent_matd3_actor_uses_own_sample_mean():
    gradients=[]
    for other_valid in (True,False):
        c=cfg(share_actor=False,share_critic=False,policy_delay=1,max_grad_norm=0)
        a=MATD3(c)
        for p in a.actor.parameters():p.data.zero_()
        a.counterfactual_q=lambda obs,replay,pi:pi[...,0]
        b=batch(c);b['valid_mask']=torch.ones(8,2,dtype=torch.bool)
        b['valid_mask'][4:,1]=other_valid
        a.update(b)
        gradients.append(a.actor.nets[0].head.bias.grad.clone())
    assert torch.equal(gradients[0],gradients[1])
    assert torch.equal(gradients[0],torch.tensor([-1.]))


@pytest.mark.parametrize('cls',[MATD3,MASAC])
def test_checkpoint_is_an_immutable_in_memory_snapshot(cls):
    c=cfg();a=cls(c);b=batch(c)
    a.update(b)
    saved=a.checkpoint()
    before={k:v.clone() for k,v in saved['model'].items()}
    a.update(b)
    assert all(torch.equal(v,saved['model'][k]) for k,v in before.items())
