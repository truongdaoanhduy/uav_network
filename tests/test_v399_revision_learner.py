"""Real-gradient checks for independently optimized critics (S2-03)."""
import copy
import pytest
import torch
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
from baselines_clean.fast_matd3_simbav2_fp32 import FastMATD3SimbaV2FP32
from baselines_clean.flash_masac_dist_fp32 import FlashMASACDistFP32

def make_batch(seed=42, size=16):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(size,6,90,generator=g);obs[...,9] = 1
    nxt = torch.randn(size,6,90,generator=g);nxt[...,9] = 1
    return dict(obs=obs,next_obs=nxt,act_cont=torch.rand(size,6,4,generator=g)*1.8-.9,
        act_disc=torch.randint(8,(size,6),generator=g),reward=torch.randn(size,generator=g),
        terminated=torch.zeros(size),alive_mask=torch.ones(size,6,dtype=torch.bool),
        next_alive_mask=torch.ones(size,6,dtype=torch.bool),
        valid_disc_mask=torch.ones(size,6,8,dtype=torch.bool),
        next_valid_disc_mask=torch.ones(size,6,8,dtype=torch.bool))

def make_agent(kind, max_norm=1e12):
    torch.manual_seed(77)
    common=dict(share_param=False,device='cpu',grad_clip_norm=max_norm)
    if kind=='matd3':
        return CanonicalMATD3FP32(**common,hidden_dims=(32,32),policy_delay=100)
    if kind=='masac':
        return CanonicalMASACFP32(**common,hidden_dims=(32,32))
    common.update(actor_hidden_dim=32,critic_hidden_dim=32,num_envs=8,
        use_obs_norm=False,use_reward_norm=False)
    if kind=='fast':
        return FastMATD3SimbaV2FP32(**common,policy_delay=100)
    return FlashMASACDistFP32(**common)

def capture_gradients(agent, batch):
    saved={}
    original=agent.critic_opt.step
    def record(*args,**kwargs):
        for name,p in agent.critic.named_parameters():
            if p.grad is not None:
                assert p.shape[0] in (6,12), (name,p.shape)
                # Flash stores Q1[0..N-1], Q2[0..N-1] on one leading axis.
                saved[name]=p.grad[[0,6] if p.shape[0]==12 else [0]].detach().clone()
        return original(*args,**kwargs)
    agent.critic_opt.step=record
    torch.manual_seed(999)
    agent.update(batch)
    return saved

@pytest.mark.parametrize('kind',['matd3','masac','fast','flash'])
@pytest.mark.parametrize('max_norm',[1e12, 1e-3])
def test_independent_critic_gradient_not_scaled_by_other_loss_masks(kind,max_norm):
    a=make_agent(kind,max_norm);b=make_agent(kind,max_norm)
    all_alive=make_batch()
    only0=copy.deepcopy(all_alive);only0['alive_mask'][:,1:]=False
    # Input, next-state targets and RNG are held fixed. Only masks of unrelated
    # critic losses differ; compare gradients BEFORE Adam's scale invariance.
    ga=capture_gradients(a,all_alive);gb=capture_gradients(b,only0)
    assert ga.keys()==gb.keys() and ga
    assert max(float(g.abs().max()) for g in ga.values())>1e-7
    for name in ga:
        torch.testing.assert_close(ga[name],gb[name],rtol=2e-5,atol=1e-7,msg=name)

@pytest.mark.parametrize('kind',['matd3','fast'])
@pytest.mark.parametrize('shared',[False,True])
def test_delayed_target_keeps_previous_critic_activity(kind,shared):
    torch.manual_seed(16)
    common=dict(share_param=shared,device='cpu',policy_delay=2,tau=0.5)
    if kind=='matd3':
        agent=CanonicalMATD3FP32(**common,hidden_dims=(32,32))
    else:
        agent=FastMATD3SimbaV2FP32(**common,actor_hidden_dim=32,
            critic_hidden_dim=32,use_obs_norm=False,use_reward_norm=False)
    active=make_batch();active['alive_mask'][:,1:]=False
    inactive=copy.deepcopy(active);inactive['alive_mask'][:]=False
    before=[p.detach().clone() for p in agent.target_critic.parameters()]
    agent.update(active)
    trained=[p.detach().clone() for p in agent.critic.parameters()]
    assert any(not torch.equal(x,y) for x,y in zip(before,trained))
    assert all(torch.equal(x,y) for x,y in zip(before,agent.target_critic.parameters()))
    agent.update(inactive)
    for old,current,actual in zip(before,trained,agent.target_critic.parameters()):
        expected=old.lerp(current,0.5)
        torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-8)
        if not shared:
            assert torch.equal(actual[1:],old[1:])

def test_flash_twin_clip_uses_one_budget_for_both_critics():
    from baselines_clean.zero_drift_distributional_fp32 import clip_grad_norm_twin_ensemble_
    p=torch.nn.Parameter(torch.zeros(4,1))
    # Two agents: twin norms (3,4) and (0,100). Each has budget one.
    p.grad=torch.tensor([[3.],[0.],[4.],[100.]])
    clip_grad_norm_twin_ensemble_([p],1.,2)
    torch.testing.assert_close(p.grad,torch.tensor([[.6],[0.],[.8],[1.]]))
