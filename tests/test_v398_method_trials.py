"""Behavioral contracts for user-requested sequential saturation remedies."""
import copy
import pytest
import torch
from audit.v398_method_trials.methods import (
    TrialSpec, build_trial, map_continuous, project_head_, masked_head_decay_,
)


def test_nested_tanh_does_not_have_claimed_global_derivative_floor():
    z = torch.tensor([25.0], dtype=torch.float64, requires_grad=True)
    a = map_continuous(z, 'soft25')
    derivative, = torch.autograd.grad(a.sum(), z)
    outer_floor = 1 - torch.tensor(2.5, dtype=torch.float64).tanh().square()
    assert 0 <= derivative.item() < outer_floor.item() * 1e-6
    assert a.abs().item() < .99


def test_sop_controls_mean_but_not_each_channel():
    z = torch.tensor([[100., 0., 0., 0.]])
    a = map_continuous(z, 'sop')
    assert a[0, 0] > .99
    assert torch.allclose(a, torch.tensor([[4., 0., 0., 0.]]).tanh())


def test_sop_has_null_common_scaling_direction_outside_unit_mean():
    z=torch.tensor([[2.,3.,4.,5.]],dtype=torch.float64,requires_grad=True)
    jac=torch.autograd.functional.jacobian(lambda x:map_continuous(x,'sop'),z).reshape(4,4)
    assert (jac.norm(dim=-1)>0).all()
    assert torch.allclose(jac@z.flatten(),torch.zeros(4,dtype=torch.float64),atol=1e-12,rtol=0)


def test_radial_tanh_origin_has_identity_jacobian_and_finite_gradient():
    z = torch.zeros(1, 4, dtype=torch.float64, requires_grad=True)
    jac = torch.autograd.functional.jacobian(lambda x: map_continuous(x, 'radial'), z)
    assert torch.isfinite(jac).all()
    assert torch.allclose(jac.reshape(4, 4), torch.eye(4, dtype=torch.float64), atol=1e-10)


def test_radial_tanh_still_loses_radial_gradient_far_out():
    z = torch.tensor([[20., 0., 0., 0.]], dtype=torch.float64, requires_grad=True)
    jac = torch.autograd.functional.jacobian(lambda x: map_continuous(x, 'radial'), z).reshape(4,4)
    assert abs(jac[0,0]) < 1e-12
    assert torch.allclose(jac[1,1], torch.tensor(.05, dtype=torch.float64))


@pytest.mark.parametrize('loss_grad', [-1., 1.])
def test_inverting_gradient_sign_and_recovery_outside_bounds(loss_grad):
    z = torch.tensor([-2., -.5, .5, 2.], requires_grad=True)
    a = map_continuous(z, 'ig')
    (a * loss_grad).sum().backward()
    ratio = (1-z.detach())/2 if loss_grad < 0 else (z.detach()+1)/2
    assert torch.allclose(z.grad, loss_grad*ratio)
    assert (a.abs() <= 1).all()
    assert z.grad[0] < 0 and z.grad[-1] > 0  # descent returns outliers inward


def test_head_bound_requires_bias_and_bias_aware_projection():
    head = torch.nn.Linear(3, 4)
    with torch.no_grad():
        head.weight.fill_(2.)
        head.bias.fill_(4.)
    project_head_(head, 4, 2.5, False, torch.tensor(True))
    assert (head.weight.norm(dim=-1) <= 2.500001).all()
    assert head(torch.ones(1,3)/3**.5).max() > 2.5
    project_head_(head, 4, 2.5, True, torch.tensor(True))
    assert ((head.weight.norm(dim=-1)+head.bias.abs()) <= 2.500001).all()
    assert head(torch.ones(1,3)/3**.5).abs().max() <= 2.500001


def test_inactive_head_constraints_do_not_drift_parameters():
    head = torch.nn.Linear(3,4)
    old = copy.deepcopy(head.state_dict())
    masked_head_decay_(head, .01, .2, torch.tensor(False))
    project_head_(head,4,.01,True,torch.tensor(False))
    assert all(torch.equal(old[k],v) for k,v in head.state_dict().items())


def tiny_batch():
    obs=torch.rand(4,2,12)
    obs[...,9]=1
    obs[...,-2:]=1
    return {'obs':obs,'next_obs':obs.clone(),'act_cont':torch.zeros(4,2,4),
            'act_disc':torch.zeros(4,2,dtype=torch.long),'reward':torch.ones(4),
            'terminated':torch.zeros(4),'valid_mask':torch.ones(4,dtype=torch.bool)}


def test_split_trunk_initial_policy_equal_but_gradient_paths_independent():
    torch.manual_seed(44)
    a=build_trial(TrialSpec(),num_agents=2,obs_dim=12,disc_dim=2,small_test=True)
    torch.manual_seed(44)
    b=build_trial(TrialSpec(split_trunk=True),num_agents=2,obs_dim=12,disc_dim=2,small_test=True)
    x=tiny_batch()['obs']
    pa=a.actor(x);pb=b.actor(x)
    assert all(torch.equal(u,v) for u,v in zip(pa,pb))
    b.actor.zero_grad(set_to_none=True)
    b.actor(x)[1].sum().backward()
    # torch.cat may allocate zero gradients for the unused slice; no influence
    # means exactly zero, not necessarily a missing Tensor.
    assert all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in b.actor.base.mlp.cont_net.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in b.actor.base.mlp.disc_net.parameters())


@pytest.mark.parametrize('family',['canonical','fast'])
def test_critic_warmup_freezes_actor_and_updates_critic_then_resumes(family):
    a=build_trial(TrialSpec(family=family,critic_warmup=2),num_agents=2,obs_dim=12,disc_dim=2,small_test=True)
    b=tiny_batch();before=copy.deepcopy(a.actor.state_dict());q=copy.deepcopy(a.critic.state_dict())
    a.update(b);a.update(b)
    assert all(torch.equal(v,a.actor.state_dict()[k]) for k,v in before.items())
    assert any(not torch.equal(v,a.critic.state_dict()[k]) for k,v in q.items())
    assert a.actor_update_count==0
    a.update(b);a.update(b)
    assert a.actor_update_count==1
    assert any(not torch.equal(v,a.actor.state_dict()[k]) for k,v in before.items())


@pytest.mark.parametrize('family',['canonical','fast'])
def test_invalid_batch_freezes_all_parameters_after_optimizer_warmed(family):
    a=build_trial(TrialSpec(family=family,head_radius=2.5 if family=='fast' else 0,head_decay=.01 if family=='fast' else 0),num_agents=2,obs_dim=12,disc_dim=2,small_test=True)
    b=tiny_batch();a.update(b);a.update(b)
    before=copy.deepcopy(a.state_dict())
    b['valid_mask'].zero_();a.update(b);a.update(b)
    assert all(torch.equal(v,a.state_dict()[k]) for k,v in before.items())


def test_trial_refuses_production_checkpoints(tmp_path):
    a=build_trial(TrialSpec(),num_agents=2,obs_dim=12,disc_dim=2,small_test=True)
    with pytest.raises(RuntimeError,match='trial'):
        a.save(tmp_path/'bad.pt')
    with pytest.raises(RuntimeError,match='trial'):
        a.load(tmp_path/'bad.pt')
    assert not (tmp_path/'bad.pt').exists()


def test_bounded_c51_value_does_not_bound_action_derivative():
    a=torch.tensor(0.,requires_grad=True)
    logits=torch.stack([-1000*a,1000*a])
    q=(logits.softmax(0)*torch.tensor([-10.,10.])).sum()
    q.backward()
    assert -10 <= q <= 10
    assert a.grad >= 9999


@pytest.mark.parametrize('family',['canonical','fast'])
def test_baseline_adapter_preserves_native_two_update_trajectory(family):
    from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
    from baselines_clean.fast_matd3_simbav2_fp32 import FastMATD3SimbaV2FP32
    kwargs=dict(num_agents=2,obs_dim=12,disc_dim=2,cont_dim=4,device='cpu',share_param=True,power_cap_w=.1,p_min_w=.025,p_max_w=.1)
    if family=='fast':
        cls=FastMATD3SimbaV2FP32
        kwargs.update(actor_hidden_dim=16,critic_hidden_dim=16,expansion=2,num_atoms=11,num_envs=8)
    else:
        cls=CanonicalMATD3FP32;kwargs['hidden_dims']=(16,16)
    torch.manual_seed(44);native=cls(**kwargs)
    torch.manual_seed(44);trial=build_trial(TrialSpec(family=family),num_agents=2,obs_dim=12,disc_dim=2,small_test=True)
    batch=tiny_batch()
    for i in range(2):
        torch.manual_seed(144+i);a=native.update(batch)
        torch.manual_seed(144+i);b=trial.update(batch)
        assert a.keys()==b.keys()
        assert all(torch.equal(a[k],b[k]) for k in a)
        assert all(torch.equal(x,y) for x,y in zip(native.actor.parameters(),trial.actor.parameters()))


def test_observation_normalization_does_not_change_dead_or_route_masks():
    a=build_trial(TrialSpec(obs_norm=True),num_agents=2,obs_dim=12,disc_dim=2,small_test=True)
    b=tiny_batch();b['obs'][:,0,9]=0
    a.obs_norm.update(b['obs'])
    cont,disc=a.act(b['obs'],explore=False)
    assert torch.equal(cont[:,0,:2],torch.zeros(4,2))
    assert torch.equal(cont[:,0,2:],-torch.ones(4,2))
    assert torch.equal(disc[:,0],torch.zeros(4,dtype=torch.uint8))
