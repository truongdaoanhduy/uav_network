import pytest
import torch
from torch import nn
from uav_baselines import Config,MATD3


def test_actor_relu_override_keeps_critic_tanh_and_final_actor_tanh():
    c=Config(agents=2,obs_dim=3,cont_dim=1,hidden=8,actor_activation='relu',critic_activation='tanh')
    a=MATD3(c)
    assert sum(isinstance(m,nn.ReLU) for m in a.actor.nets[0].body)==2
    assert not any(isinstance(m,nn.Tanh) for m in a.actor.nets[0].body)
    assert sum(isinstance(m,nn.Tanh) for m in a.critic.q1[0].body)==2
    with torch.no_grad():
        for p in a.actor.parameters():p.zero_()
        a.actor.nets[0].head.bias.fill_(5)
    action,raw,_=a.policy(torch.zeros(3,2,3))
    assert torch.equal(raw,torch.full_like(raw,5.))
    assert torch.equal(action,raw.tanh())


def test_activation_change_preserves_initial_parameter_draws():
    def make(actor_act,critic_act):
        torch.manual_seed(44)
        return MATD3(Config(agents=2,obs_dim=3,cont_dim=1,hidden=8,
                           actor_activation=actor_act,critic_activation=critic_act))
    baseline=make('tanh','tanh');relu=make('relu','tanh');both=make('relu','relu')
    for current in (relu,both):
        assert all(torch.equal(v,current.state_dict()[k]) for k,v in baseline.state_dict().items())


def test_normalization_does_not_change_alive_or_route_mask_semantics():
    c=Config(agents=2,obs_dim=5,cont_dim=1,disc_dim=2,alive_index=0,hidden=8,obs_normalization=True)
    a=MATD3(c)
    raw=torch.tensor([[[1.,2.,-3.,1.,0.],[1.,4.,3.,1.,1.]],
                      [[1.,4.,3.,1.,1.],[0.,0.,0.,1.,0.]]])
    alive=a.alive(raw);routes=a.valid_routes(raw)
    a.obs_stats.observe(raw,alive)
    normalized=a.obs_stats(raw)
    assert torch.isfinite(normalized).all()
    assert torch.equal(a.alive(raw),alive) and torch.equal(a.valid_routes(raw),routes)
    assert (normalized[...,0][alive]==0).all()  # Constant alive feature is centered.
    action,_,_=a.policy(raw)
    assert action[1,1,0]==0 and torch.equal(action[1,1,1:],torch.tensor([1.,0.]))


def test_invalid_actor_activation_is_rejected():
    with pytest.raises(ValueError,match='activation'):
        Config(actor_activation='invalid')
