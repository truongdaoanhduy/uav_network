"""The opt-in experiment must restore a gradient before tanh, respecting masks."""
import pytest
import torch
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32


def model(coefficient,*,shared=True,fixed=None):
    kwargs={} if coefficient is None else {'pre_tanh_reg':coefficient}
    result=CanonicalMATD3FP32(num_agents=3,obs_dim=16,cont_dim=5,disc_dim=0,
        hidden_dims=(8,8),share_param=shared,device='cpu',gamma=0.,policy_delay=1,
        critic_lr=0.,fixed_rf_power_w=fixed,**kwargs)
    with torch.no_grad():
        for p in result.actor.parameters():p.zero_()
        for p in result.critic.parameters():p.zero_()
        result.actor.mlp.net[-1].bias.fill_(10.)
    return result


def batch(*,dead=False):
    obs=torch.zeros(4,3,16);obs[...,9]=0. if dead else 1.
    return dict(obs=obs,next_obs=obs.clone(),act_cont=torch.zeros(4,3,5),
                reward=torch.zeros(4,3),terminated=torch.ones(4),truncated=torch.zeros(4))


def test_legacy_zero_penalty_has_no_restoring_gradient_at_exact_fp32_saturation():
    agent=model(None);before=agent.actor.mlp.net[-1].bias.detach().clone()
    agent.update(batch())
    assert torch.equal(agent.actor.mlp.net[-1].bias,before)


@pytest.mark.parametrize('shared',[True,False])
def test_opt_in_penalty_moves_saturated_logits_inward_and_logs_separate_losses(shared):
    agent=model(.001,shared=shared);bias=agent.actor.mlp.net[-1].bias
    before=bias.detach().clone();metrics=agent.update(batch())
    assert torch.all(bias<before)
    assert metrics['actor_rl_loss']==0
    assert metrics['actor_pre_tanh_penalty']==pytest.approx(100. if shared else 300.)
    torch.testing.assert_close(metrics['actor_loss'],metrics['actor_rl_loss']+
                               metrics['actor_pre_tanh_regularization'])


def test_regularization_excludes_fixed_rf_and_all_dead_actors():
    agent=model(.001,fixed=(.05,.05,.05));bias=agent.actor.mlp.net[-1].bias
    before=bias.detach().clone();agent.update(batch())
    assert torch.all(bias[:2]<before[:2])
    assert torch.equal(bias[2:],before[2:])
    state={k:v.detach().clone() for k,v in agent.state_dict().items()}
    clocks={id(p):s['step'].clone() for p,s in agent.actor_opt.state.items()}
    agent.update(batch(dead=True))
    for key,value in state.items():assert torch.equal(agent.state_dict()[key],value),key
    for p,s in agent.actor_opt.state.items():assert torch.equal(s['step'],clocks[id(p)])


@pytest.mark.parametrize('coefficient',[-1.,float('nan'),float('inf'),True])
def test_regularizer_config_rejects_invalid_values(coefficient):
    with pytest.raises((TypeError,ValueError),match='pre_tanh_reg'):
        model(coefficient)
