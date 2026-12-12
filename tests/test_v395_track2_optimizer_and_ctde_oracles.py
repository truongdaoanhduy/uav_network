"""Mathematical reference oracles: Adam, per-agent masks, CTDE action replacement.

CPU numerical comparisons to independent torch.optim.Adam, real Q tensors and
manually calculated MASAC Bellman targets. No GPU parity claim.
"""
from __future__ import annotations
import copy
import pytest
import torch
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32
from tests.test_v395_track2_algorithm_contracts import agent_for,batch_for


def test_t2_adam_fp32_shared_equals_pytorch_adam_when_active_twelve_steps():
    torch.manual_seed(300)
    original=torch.randn(7,9,dtype=torch.float32)
    p0=torch.nn.Parameter(original.clone());p1=torch.nn.Parameter(original.clone())
    mine=ZeroDriftMaskedAdamFP32([p0],lr=3e-4,eps=1e-8)
    ref=torch.optim.Adam([p1],lr=3e-4,eps=1e-8,fused=False)
    for i in range(12):
        grad=torch.randn_like(p0)*(i+1.)/3.
        p0.grad=grad.clone();p1.grad=grad.clone()
        mine.step(torch.tensor(True));ref.step()
        torch.testing.assert_close(p0,p1,rtol=1e-5,atol=1e-6)
        for name in ('exp_avg','exp_avg_sq'):
            torch.testing.assert_close(mine.state[p0][name],ref.state[p1][name],rtol=1e-5,atol=1e-6)
        assert mine.state[p0]['step'].item()==ref.state[p1]['step'].item()==i+1


def test_t2_adam_fp32_per_agent_equal_independent_adam_on_variable_liveness():
    torch.manual_seed(301)
    N=3; x=torch.randn(N,8,dtype=torch.float32)
    param=torch.nn.Parameter(x.clone())
    opt=ZeroDriftMaskedAdamFP32([param],lr=3e-4,num_agents=N)
    refs=[torch.nn.Parameter(x[i].clone()) for i in range(N)]
    adam=[torch.optim.Adam([p],lr=3e-4,fused=False) for p in refs]
    masks=[[True,True,True],[True,False,True],[False,False,True],
           [True,False,False],[False,True,False],[False,False,False],
           [True,True,True],[True,False,True]]
    for step,mask in enumerate(masks):
        g=torch.randn_like(param)
        param.grad=g.clone();active=torch.tensor(mask,dtype=torch.bool)
        opt.step(active)
        for i in range(N):
            if mask[i]:
                refs[i].grad=g[i].clone();adam[i].step()
            torch.testing.assert_close(param[i],refs[i],rtol=1e-5,atol=1e-6)
            st=opt.state[param]
            for name in ('exp_avg','exp_avg_sq'):
                expected=adam[i].state[refs[i]].get(name,torch.zeros_like(refs[i]))
                torch.testing.assert_close(st[name][i],expected,rtol=1e-5,atol=1e-6)
            step_ref=adam[i].state[refs[i]].get('step',torch.tensor(0.)).item()
            assert st['step'][i].item()==step_ref


@pytest.mark.parametrize('algo',('matd3','masac'))
def test_t2_ctde_uses_replay_teammates_for_matd3_and_current_teammates_for_masac(algo):
    torch.manual_seed(302)
    agent=agent_for(algo,shared=False)
    b=batch_for(seed=303)
    capture=[]
    def hook(mod,inputs,output):
        if not mod.training:pass
        capture.append(inputs[0].detach().clone())
    h=agent.critic.q1.register_forward_hook(hook)
    try:
        agent.update_steps=1  # force MATD3 actor branch on this update
        agent.update(b)
    finally:h.remove()
    assert len(capture)>=2,('Critic online+actor forward not found',len(capture))
    n,B=agent.num_agents,b['obs'].shape[0]
    act=capture[-1][...,-n*agent.act_dim_per_agent:].reshape(n,B,n,agent.act_dim_per_agent)
    for i in range(n):
        for j in range(n):
            if i==j:continue
            if algo=='matd3':
                replay_c=b['act_cont'][:,j]
                replay_d=torch.nn.functional.one_hot(b['act_disc'][:,j].long(),8).float()
                expected=torch.cat([replay_c,replay_d],dim=-1)
                torch.testing.assert_close(act[i,:,j],expected,atol=0,rtol=0)
            else:
                # Every row uses identical sampled current action for agent j,
                # only its autograd status differs (detached vs own actor).
                torch.testing.assert_close(act[i,:,j],act[j,:,j],atol=0,rtol=0)
                assert not torch.equal(act[i,:,j,:4],b['act_cont'][:,j]),'MASAC cannot reuse stale teammates'


def test_t2_masac_team_soft_bellman_entropy_sums_only_alive_agents():
    torch.manual_seed(304)
    agent=agent_for('masac',shared=True)
    b=batch_for(seed=305,B=4,alive=(True,True,False))
    b['reward'].zero_()
    original=agent._sample_policy
    next_data=b['next_obs']
    def sample_for_target(obs,alive,**kwargs):
        if obs.data_ptr()!=next_data.data_ptr():return original(obs,alive,**kwargs)
        B,N,D=obs.shape
        a=torch.zeros((B,N,agent.cont_dim),dtype=torch.float32)
        logpc=torch.where(alive,torch.full((B,N),-1.),torch.zeros(B,N))
        disc=torch.zeros(B,N,8);disc[...,0]=1.
        logpd=torch.where(alive,torch.full((B,N),-.5),torch.zeros(B,N))
        valid=torch.zeros(B,N,8,dtype=torch.bool);valid[...,0]=True
        return a,logpc,disc,torch.zeros(B,N,dtype=torch.long),logpd,valid
    agent._sample_policy=sample_for_target
    def zero_target(q_in):
        return (torch.zeros(q_in.shape[0]),torch.zeros(q_in.shape[0]))
    agent.target_critic.forward=zero_target
    result=agent.update(b)
    with torch.no_grad():
        ac=float(agent.cfg.init_alpha_c);ad=float(agent.cfg.init_alpha_d)
        # E = alive2*(ac * (-1) + ad * (-.5)) = -0.6
        expected=agent.cfg.gamma*(2*(ac+ad*.5))
    torch.testing.assert_close(result['target_q_mean'],torch.tensor(expected),rtol=1e-6,atol=1e-6)


@pytest.mark.parametrize('algo',('matd3','masac'))
def test_t2_bad_replay_mask_does_not_advance_critic_target(algo):
    agent=agent_for(algo,shared=True)
    b=batch_for(seed=306)
    for _ in range(4):agent.update(b)
    old=[x.detach().clone() for x in agent.target_critic.parameters()]
    b['valid_mask'].fill_(False)
    for _ in range(2):agent.update(b)
    for x,y in zip(old,agent.target_critic.parameters()):assert torch.equal(x,y)


@pytest.mark.parametrize('algo',('matd3','masac'))
def test_t2_checkpoint_reload_preserves_optimizer_masked_timesteps(algo,tmp_path):
    agent=agent_for(algo,shared=False)
    b=batch_for(seed=307)
    for _ in range(3):agent.update(b)
    b['obs'][:,1,9]=0.;b['next_obs'][:,1,9]=0.
    for _ in range(2):agent.update(b)
    path=tmp_path/(algo+'.pt');agent.save(path)
    loaded=agent_for(algo,shared=False);loaded.load(path)
    for p,q in zip(agent.actor.parameters(),loaded.actor.parameters()):
        for k in ('exp_avg','exp_avg_sq','step'):
            torch.testing.assert_close(agent.actor_opt.state[p][k],loaded.actor_opt.state[q][k],atol=0,rtol=0)


def test_t2_optional_fixed_hello_preserves_executed_abi_and_zero_analytic_entropy():
    from baselines_clean.matd3_benchmarl_fp32 import Neighbor82ActionAdapter
    a=Neighbor82ActionAdapter(cont_dim=4,disc_dim=8,p_min_w=.025,p_max_w=.1,
                              power_cap_w=.1,fixed_rf_power_w=(.1,None))
    alive=torch.tensor([[True,False]])
    raw=torch.tensor([[[.6,.8,-.8,.3],[.6,.8,.5,.9]]])
    out=a.apply_continuous(raw,alive)
    assert out[0,0,2].item()==1.0
    assert out[0,0,3].item()==pytest.approx(.3)
    torch.testing.assert_close(out[0,1],torch.tensor([0.,0.,-1.,-1.]))
    assert a.learned_cont_mask==(True,True,False,True)
    # Replace config with a fixed HELLO and ensure alpha_c uses only 3 learned axes.
    from baselines_clean.masac_benchmarl_fp32 import MASACConfig,CanonicalMASACFP32
    model=CanonicalMASACFP32(MASACConfig(num_agents=3,obs_dim=24,cont_dim=4,disc_dim=8,
        hidden_dims=(32,32),p_min_w=.025,p_max_w=.1,power_cap_w=.1,
        fixed_rf_power_w=(.1,None)),device='cpu')
    assert model.target_entropy_c == -3.
    obs=batch_for(seed=309)['obs'];alive=obs[...,9]>.5
    _,logpi,_,_,_,_=model._sample_policy(obs,alive,deterministic=True)
    mean,logstd,_=model.actor(obs)
    u=mean
    logp_u=-.5*((2*logstd)+__import__('math').log(2*__import__('math').pi))
    logjac=2*(__import__('math').log(2)-u-torch.nn.functional.softplus(-2*u))
    expected=((logp_u-logjac)*torch.tensor([1.,1.,0.,1.])).sum(-1)
    torch.testing.assert_close(logpi,expected,atol=1e-6,rtol=1e-6)


def test_t2_old_independent_adam_optimizer_step_shape_rejected_early():
    opt=ZeroDriftMaskedAdamFP32([torch.nn.Parameter(torch.randn(3,4))],num_agents=3)
    old=copy.deepcopy(opt.state_dict())
    key=next(iter(old['state']))
    old['state'][key]['step']=torch.tensor(10.)
    with pytest.raises(ValueError,match='step shape incompatible'):
        opt.load_state_dict(old)
