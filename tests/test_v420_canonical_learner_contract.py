"""Numerical regressions for independent losses, warmup and policy loading."""
import math
import pytest
import torch
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
from baselines_clean.unified_e2e_agents_v414 import build_agent,sample_uniform_warmup_actions


def batch():
    torch.manual_seed(12)
    obs=torch.randn(4,3,16);obs[...,9]=1
    obs[2:,1:,9]=0
    return dict(obs=obs,next_obs=obs.clone(),act_cont=torch.zeros(4,3,2),
                reward=torch.randn(4,3),terminated=torch.ones(4),truncated=torch.zeros(4))


def agent(cls,**kw):
    return cls(num_agents=3,obs_dim=16,cont_dim=2,disc_dim=0,
               hidden_dims=(8,8),share_param=False,device='cpu',gamma=0.,**kw)


@pytest.mark.parametrize('cls',[CanonicalMATD3FP32,CanonicalMASACFP32])
def test_independent_critic_loss_is_sum_of_each_agents_masked_mse(cls):
    m=agent(cls);data=batch();observed=[]
    hook=m.critic.register_forward_hook(lambda mod,args,out:observed.append(tuple(x.detach().clone() for x in out)))
    metrics=m.update(data);hook.remove()
    q1,q2=observed[0];w=(data['obs'][...,9]>.5).float()
    errors=(q1-data['reward']).square()+(q2-data['reward']).square()
    expected=((errors*w).sum(0)/w.sum(0).clamp_min(1)).sum()
    torch.testing.assert_close(metrics['critic_loss'],expected)


def test_independent_matd3_actor_uses_each_full_objective():
    m=agent(CanonicalMATD3FP32,policy_delay=1,actor_lr=0.)
    data=batch();metrics=m.update(data)
    obs=data['obs'];alive=m.adapter.get_alive_mask(obs)
    raw,_=m.actor(obs);action=m.adapter.apply_continuous(raw,alive)
    eye=m._agent_mask_eye.view(3,1,3,1)
    actions=torch.where(eye,action.unsqueeze(0),data['act_cont'].unsqueeze(0)).reshape(3,4,-1)
    state=m._build_state(obs,None).unsqueeze(0).expand(3,-1,-1)
    q=m.critic.q1_forward(torch.cat([state,actions],-1))
    expected=(-(q*alive).sum(0)/alive.sum(0).clamp_min(1)).sum()
    torch.testing.assert_close(metrics['actor_loss'],expected)


def test_matd3_radial_warmup_is_selected_by_builder():
    model=build_agent('matd3',True,3,16,5,0,torch.device('cpu'),44,xy_geometry='radial_disk')
    assert model.xy_geometry=='radial_disk'
    obs=torch.zeros(3000,3,16);obs[...,9]=1
    cont,_=sample_uniform_warmup_actions(obs,model.adapter,0,xy_geometry=model.xy_geometry)
    assert (cont[...,:2].norm(dim=-1)>.9999).float().mean()<.01


def test_masac_capped_rf_log_density_includes_affine_jacobian():
    opts=dict(num_agents=3,obs_dim=16,cont_dim=5,disc_dim=0,hidden_dims=(8,8),device='cpu')
    full=CanonicalMASACFP32(power_cap_w=.1,**opts)
    capped=CanonicalMASACFP32(power_cap_w=.05,**opts);capped.load_state_dict(full.state_dict())
    obs=torch.zeros(4,3,16);obs[...,9]=1;alive=full.adapter.get_alive_mask(obs)
    p=full._sample_policy(obs,alive,deterministic=True)[1]
    q=capped._sample_policy(obs,alive,deterministic=True)[1]
    torch.testing.assert_close(q-p,torch.full_like(p,-3*math.log(1/3)))


def test_weights_only_masac_load_preserves_temperature_optimizer_clocks(tmp_path):
    trained=agent(CanonicalMASACFP32);trained.update(batch())
    path=tmp_path/'policy.pt';trained.save(path)
    fresh=agent(CanonicalMASACFP32)
    before={k:v.clone() for k,v in fresh.alpha_c_opt.state_dict().items()}
    fresh.load(path,load_optimizers=False)
    for k,v in fresh.alpha_c_opt.state_dict().items():assert torch.equal(v,before[k])


@pytest.mark.parametrize('cls',[CanonicalMATD3FP32,CanonicalMASACFP32])
def test_update_exposes_finite_detached_failure_diagnostics(cls):
    m=agent(cls,**({'policy_delay':1} if cls is CanonicalMATD3FP32 else {}))
    values=m.update(batch())
    for key in ('critic_grad_norm','actor_grad_norm','td_error_abs_mean','q_gap_abs_mean',
                'pre_tanh_sat_frac','xy_action_abs_mean','xy_action_std'):
        assert key in values
        assert values[key].ndim==0 and not values[key].requires_grad
        assert torch.isfinite(values[key])
    assert 0<=values['pre_tanh_sat_frac']<=1


def test_matd3_reports_actual_actor_update_schedule():
    m=agent(CanonicalMATD3FP32,policy_delay=2)
    assert 'actor_loss' not in m.update(batch())
    assert 'actor_loss' in m.update(batch())
