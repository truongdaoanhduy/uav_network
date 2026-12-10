"""G11 CPU independent TD3/MATD3 invariants for real hybrid learner V344.

No toy reimplementation of target Bellman formula. Q constants are injected
into actual target networks, then actual update() must match independent math.
"""
import math
import pytest
import torch
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344


def _obs(batch=3, *, alive=True, allow_gcs=True):
    o=torch.zeros((batch,6,95),dtype=torch.float32)
    o[...,9]=1. if alive else 0.
    o[...,87]=1.
    if allow_gcs:o[...,94]=1.
    return o


def _batch(model,obs=None,*,rewards=None,terminal=None):
    if obs is None:obs=_obs()
    a=model.act(obs,deterministic=True)
    b=obs.shape[0]
    return dict(observation=obs,next_observation=obs.clone(),
        continuous=a['continuous'].clone(),one_hot=a['one_hot'].clone(),
        reward=(rewards if rewards is not None else torch.ones(b)),
        terminated=(terminal if terminal is not None else torch.zeros(b)))


def _snapshot(modules):
    return [p.detach().clone() for p in modules.parameters()]


def _same(a,modules):
    return all(torch.equal(p,q) for p,q in zip(a,modules.parameters()))


def test_twin_critic_clipped_double_q_matches_exact_independent_bellman_oracle():
    m=HybridMATD3V344(seed=44)
    m.policy_delay=1000
    for i in range(6):
        for q in (m.critic1[i],m.critic2[i]):
            with torch.no_grad():
                for p in q.parameters():p.zero_()
        for q,value in ((m.target_critic1[i],10.),(m.target_critic2[i],-5.)):
            with torch.no_grad():
                for p in q.parameters():p.zero_()
                q[-1].bias.fill_(value)
    rewards=torch.tensor([1.,3.,-2.])
    terminal=torch.tensor([0.,1.,0.])
    batch=_batch(m,_obs(batch=3),rewards=rewards,terminal=terminal)
    result=m.update(batch)
    y=rewards+.99*(1.-terminal)*(-5.)
    # Both online critics predict zero BEFORE their respective optimizers.
    assert result['critic_loss']==pytest.approx(float(2*y.square().mean()),rel=1e-6,abs=1e-6)
    assert result['actor_loss'] is None
    assert len(m.critic1)==len(m.critic2)==len(m.target_critic1)==len(m.target_critic2)==6


def test_actor_and_target_freeze_on_first_step_then_update_only_on_second():
    m=HybridMATD3V344(seed=44)
    original_actor=_snapshot(m.actors)
    original_target_actor=_snapshot(m.target_actors)
    original_target_q1=_snapshot(m.target_critic1)
    original_online_q1=_snapshot(m.critic1)
    batch=_batch(m,_obs(batch=4))
    x=m.update(batch)
    assert m.updates==1 and x['actor_loss'] is None
    assert _same(original_actor,m.actors)
    assert _same(original_target_actor,m.target_actors)
    assert _same(original_target_q1,m.target_critic1)
    assert not _same(original_online_q1,m.critic1)
    x=m.update(batch)
    assert m.updates==2 and x['actor_loss'] is not None
    assert math.isfinite(float(x['actor_loss']))
    assert not _same(original_actor,m.actors)
    assert not _same(original_target_actor,m.target_actors)
    assert not _same(original_target_q1,m.target_critic1)
    # Polyak target precisely (1-tau)*old + tau*new for every parameter.
    tau=m.tau
    for old,now,target in zip(original_target_actor,m.actors.parameters(),m.target_actors.parameters()):
        torch.testing.assert_close(target,(1-tau)*old+tau*now,atol=1e-7,rtol=1e-6)


def test_target_policy_noise_only_4_continuous_not_categorical_or_self_mask():
    m=HybridMATD3V344(seed=44)
    o=_obs(batch=64)
    for u in range(6):o[:,u,u+88]=0.
    o[::2,0,94]=0.
    with torch.no_grad():
        m.target_noise=0.
        a0=m._target_actions(o)
        m.target_noise=.2
        torch.manual_seed(23)
        a1=m._target_actions(o)
    assert a0.shape==a1.shape==(64,6,12)
    torch.testing.assert_close(a1[...,4:],a0[...,4:],rtol=0,atol=0)
    assert not torch.equal(a0[...,:4],a1[...,:4])
    assert bool((a1[...,:4].abs()<=1.).all())
    assert bool((a1[...,:2].norm(dim=-1)<=1.000001).all())
    assert bool((a1[...,4:].sum(-1)==1).all())
    assert bool((a1[:,0,4:][::2,7]==0).all())
    for u in range(6):assert bool((a1[:,u,4+u+1]==0).all())


def test_exhausted_actor_has_zero_executed_actions_and_skips_adam_step():
    m=HybridMATD3V344(seed=44)
    b=_batch(m,_obs(batch=4,alive=True))
    m.update(b);m.update(b)
    prev=_snapshot(m.actors)
    exhausted=_obs(batch=4,alive=False)
    dead=_batch(m,exhausted)
    assert bool((dead['continuous'][...,:2]==0).all())
    assert bool((dead['continuous'][...,2:]==-1).all())
    assert bool((dead['one_hot'][...,0]==1).all())
    x=m.update(dead);assert x['actor_loss'] is None
    x=m.update(dead);assert x['actor_loss'] is not None
    assert _same(prev,m.actors)
    with torch.no_grad():
        zero=m._target_actions(exhausted)
    assert bool((zero[...,:2]==0).all())
    assert bool((zero[...,2:4]==-1).all())
    assert bool((zero[...,4]==1).all())


def test_actor_update_reports_data_power_tanh_saturation_alongside_hello_and_motion():
    m=HybridMATD3V344(seed=44)
    b=_batch(m,_obs(batch=4))
    assert m.update(b)['actor_loss'] is None
    result=m.update(b)
    for k in ('motion_tanh_saturation_fraction',
              'hello_power_tanh_saturation_fraction',
              'data_power_tanh_saturation_fraction'):
        assert k in result, f'Missing critical power-head diagnostic: {k}'
        assert 0.<=result[k]<=1. and math.isfinite(float(result[k]))


def test_data_tanh_saturation_diagnostic_detects_pinned_power_head():
    m=HybridMATD3V344(seed=44)
    with torch.no_grad():
        for actor in m.actors:
            actor[-1].weight[3,:].zero_()
            actor[-1].bias[3]=5.0
    b=_batch(m,_obs(batch=4))
    m.update(b)
    result=m.update(b)
    assert result['data_power_tanh_saturation_fraction']==1.0
    assert result['data_power_pre_tanh_abs_mean']>4.0
    assert 'motion_tanh_saturation_fraction' in result
    assert 'hello_power_tanh_saturation_fraction' in result
    assert float(result['critic_loss'])>=0


def test_real_v358_matd3_cpu_pilot_exposes_data_saturation_in_last_loss():
    from scripts.gpu.train_joint_radio_v345 import run_joint_radio_cpu_v345
    rec=run_joint_radio_cpu_v345(
        envs=4,steps=6,seed=44,batch_size=8,learning_starts=2,
        updates_per_step=1,epsilon=.3,radio_idle_power_w=.2,
        radio_rx_power_w=.25)
    assert rec['training_updates']==4
    assert rec['losses_finite'] and rec['mac_overflow_worlds']==0
    for key in ('data_power_tanh_saturation_fraction',
                'data_power_pre_tanh_abs_mean'):
        assert key in rec['last_loss']
        assert math.isfinite(float(rec['last_loss'][key]))
    assert 0<=rec['last_loss']['data_power_tanh_saturation_fraction']<=1
    assert rec['last_loss']['data_power_pre_tanh_abs_mean']>=0
