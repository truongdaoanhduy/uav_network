"""Regularization must provide a gradient even after FP32 tanh is exactly one."""
import pytest
import torch
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32


def make(weight, shared=True):
    torch.manual_seed(44)
    a = CanonicalMATD3FP32(device="cpu", num_agents=2, obs_dim=24,
        cont_dim=4, disc_dim=8, hidden_dims=(16, 16), alive_obs_idx=0,
        share_param=shared, policy_delay=1, pre_tanh_l2_weight=weight,
        p_min_w=.025, p_max_w=.1, power_cap_w=.1,
        fixed_rf_power_w=(None, .025))
    with torch.no_grad():
        for p in a.actor.parameters():
            p.zero_()
        tail = a.actor.mlp.net[-1]
        tail.bias[..., :4].fill_(20.)
        for p in a.critic.parameters():
            p.zero_()
        for p in a.target_critic.parameters():
            p.zero_()
    return a, tail


def samples():
    obs = torch.zeros(4, 2, 24)
    obs[..., 0] = 1
    obs[..., -8:] = 1
    return dict(obs=obs, next_obs=obs.clone(), act_cont=torch.zeros(4,2,4),
        act_disc=torch.zeros(4,2,dtype=torch.uint8), reward=torch.zeros(4),
        terminated=torch.ones(4), truncated=torch.zeros(4),
        valid_mask=torch.ones(4,dtype=torch.bool))


@pytest.mark.parametrize("shared", [True, False])
def test_l2_recovers_fully_saturated_live_axes_but_not_fixed_rf(shared):
    baseline, base_head = make(0., shared)
    regularized, reg_head = make(.1, shared)
    b = samples()
    assert torch.equal(regularized.actor(b['obs'])[0], torch.ones(4,2,4))
    before_base = base_head.bias.detach().clone()
    before_reg = reg_head.bias.detach().clone()
    baseline.update(b)
    result = regularized.update(b)
    assert torch.equal(base_head.bias, before_base)
    assert torch.all(reg_head.bias[..., :3] < before_reg[..., :3])
    assert torch.equal(reg_head.bias[..., 3], before_reg[..., 3])
    assert result['pre_tanh_l2_penalty'].item() == pytest.approx(400.)


@pytest.mark.parametrize("shared", [True, False])
def test_invalid_or_dead_batch_freezes_regularized_actor_and_optimizer(shared):
    a, _ = make(.1, shared)
    b = samples()
    a.update(b)  # populate optimizer momentum first
    before = {k: v.detach().clone() for k,v in a.state_dict().items()}
    b['valid_mask'].fill_(False)
    result = a.update(b)
    assert result['pre_tanh_l2_penalty'].item() == 0
    assert all(torch.equal(before[k], v) for k,v in a.state_dict().items())
    b['valid_mask'].fill_(True)
    b['obs'][..., 0] = 0
    b['next_obs'][..., 0] = 0
    result = a.update(b)
    assert result['pre_tanh_l2_penalty'].item() == 0
    assert all(torch.equal(before[k], v) for k,v in a.state_dict().items())
