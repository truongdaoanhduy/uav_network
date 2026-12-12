"""Independent numerical oracles; no mission-quality claim from saturation."""
import copy
import math
import pytest
import torch
from tests.test_v399_revision_checkpoints import make_agent
from tests.test_v398_method_trials import tiny_batch


@pytest.mark.parametrize('kind',['matd3','masac'])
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
