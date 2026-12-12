"""Independent numerical oracles; no mission-quality claim from saturation."""
import copy
import math
import pytest
import torch
from tests.test_v399_revision_checkpoints import make_agent
from tests.test_v398_method_trials import tiny_batch


@pytest.mark.parametrize('kind',['matd3','masac','fast','flash'])
def test_saturation_metrics_distinguish_unmeasured_and_mask_fixed_channels(kind):
    a=make_agent(kind,critic_warmup_updates=2,fixed_rf_power_w=(.05,None))
    b=tiny_batch()
    for _ in range(2):
        m=a.update(b)
        assert m['actor_diagnostics_count']==0
        assert not m['actor_diagnostics_measured']
    for _ in range(2): m=a.update(b)
    # 4 rows, 2 alive agents, 3 learned channels (one fixed RF channel omitted).
    assert m['actor_diagnostics_count']==24
    assert m['actor_diagnostics_measured']
    assert torch.equal(m['actor_component_tanh_grad_mean'],m['actor_tanh_grad_mean'])
    b['valid_mask'].zero_()
    for _ in range(2): m=a.update(b)
    assert m['actor_diagnostics_count']==0 and not m['actor_diagnostics_measured']


@pytest.mark.parametrize('cont_dim',[4,5])
def test_fast_projection_is_invoked_after_optimizer_and_freezes_dead_agent(cont_dim,monkeypatch):
    from baselines_clean import fast_matd3_simbav2_fp32 as fast
    a=make_agent('fast',cont_dim=cont_dim,critic_warmup_updates=0,policy_delay=1)
    b=tiny_batch();b['act_cont']=torch.zeros(4,2,cont_dim)
    b['obs'][:,1,9]=0;b['next_obs'][:,1,9]=0
    with torch.no_grad():
        a.actor.head.weight[:,:,:cont_dim].mul_(10000)
        a.actor.head.bias[:,:,:cont_dim].fill_(10.)
    dead={k:p.detach()[1].clone() for k,p in a.actor.named_parameters()}
    actual=fast.project_active_cont_head_;seen=[]
    def observed(head,c,bound,active_mask=None):
        discrete_w=head.weight[:,:,c:].clone();discrete_b=head.bias[:,:,c:].clone()
        assert (head.weight[0,:,:c].norm(dim=0)+head.bias[0,0,:c].abs()).max()>2.5
        result=actual(head,c,bound,active_mask)
        assert torch.equal(discrete_w,head.weight[:,:,c:])
        assert torch.equal(discrete_b,head.bias[:,:,c:])
        seen.append(int(result));return result
    monkeypatch.setattr(fast,'project_active_cont_head_',observed)
    a.update(b)
    assert seen==[1] and int(a.head_bound_activation_count)==1
    for k,p in a.actor.named_parameters(): assert torch.equal(dead[k],p[1]),k
    assert (a.actor.head.weight[0,:,:cont_dim].norm(dim=0)+a.actor.head.bias[0,0,:cont_dim].abs()).max()<=2.500001
    with torch.no_grad():
        _,_,z=a.actor(a.obs_norm.normalize(b['obs']),return_pre_tanh=True)
    assert z[:,0].abs().max()<=2.500001


@pytest.mark.parametrize('chunk',[1,3,1024])
@pytest.mark.parametrize('with_entropy',[False,True])
def test_c51_projection_matches_scalar_mass_transport_oracle(chunk,with_entropy):
    from baselines_clean.zero_drift_distributional_fp32 import c51_categorical_projection_deterministic
    support=torch.linspace(-2.,2.,5)
    probs=torch.tensor([[.1,.2,.3,.2,.2],[.5,0,0,0,.5],[0,0,1.,0,0],[.2]*5])
    reward=torch.tensor([-20.,20.,0.,.25]);live=torch.tensor([1.,0.,1.,1.])
    ent=torch.tensor([.1,.2,0.,.3]) if with_entropy else None
    got=c51_categorical_projection_deterministic(probs,reward,live,.9,support,-2.,2.,chunk,entropy_term=ent)
    expected=torch.zeros_like(probs,dtype=torch.float64)
    for i in range(4):
        for j in range(5):
            target=min(2.,max(-2.,float(reward[i])+.9*float(live[i])*(float(support[j])-(float(ent[i]) if ent is not None else 0))))
            location=target+2.;lo=math.floor(location);hi=math.ceil(location)
            expected[i,lo]+=float(probs[i,j])*(1.-(location-lo))
            expected[i,hi]+=float(probs[i,j])*(location-lo)
    torch.testing.assert_close(got.double(),expected,atol=3e-7,rtol=2e-6)
    torch.testing.assert_close(got.sum(-1),torch.ones(4),atol=2e-7,rtol=0)
    assert torch.all(got>=0)


def test_independent_pretanh_penalty_and_deadzone_have_exact_masked_gradient():
    # Difference of gradients cancels the critic contribution. Check raw logits,
    # not atanh(tanh(z)), including asymmetric liveness and a fixed RF channel.
    agents=[make_agent('matd3',critic_warmup_updates=0,policy_delay=1,
        pre_tanh_l2_weight=w,pre_tanh_deadzone_tau=.2,grad_clip_norm=1e12,
        fixed_rf_power_w=(.05,None)) for w in (0.,.7)]
    b=tiny_batch();b['obs'][1:,1,9]=0;b['next_obs'][1:,1,9]=0
    with torch.no_grad():
        for a in agents:
            a.actor.mlp.net[-1].bias.add_(.6)
    reference=copy.deepcopy(agents[1])
    raw=reference.actor(reference._norm_obs(b['obs']),return_pre_tanh=True)[2]
    mask=(b['obs'][...,9]>0).float().unsqueeze(-1)*reference._pre_tanh_learned_mask
    per=((raw.abs()-.2).relu().square()*mask).sum((0,2))/mask.sum((0,2)).clamp_min(1.)
    (.7*per.mean()).backward()
    expected=[p.grad.clone() for p in reference.actor.parameters()]
    captured=[]
    for a in agents:
        def record(active,a=a):captured.append([p.grad.clone() for p in a.actor.parameters()])
        a.actor_opt.step=record
        torch.manual_seed(77);a.update(b)
    for g0,g1,oracle in zip(*captured,expected):
        torch.testing.assert_close(g1-g0,oracle,atol=2e-6,rtol=3e-5)
