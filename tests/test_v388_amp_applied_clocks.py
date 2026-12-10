"""Real skipped FP16 optimizer steps must not advance algorithm clocks/targets."""
import pytest
import torch
from tests.test_v60_algorithm_smoke import _config,_batch
from uav_network.algorithms.matd3.learner import MATD3
from uav_network.algorithms.masac.learner import MASAC

@pytest.mark.parametrize('algorithm,cls',[('matd3',MATD3),('masac',MASAC)])
def test_skipped_critic_cannot_advance_policy_or_targets(algorithm,cls):
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config(algorithm);c.runtime.amp_mode='fp16'
    if algorithm=='matd3':c.matd3.policy_delay=1
    m=cls(c,21,126);before=[p.detach().clone() for p in m.target_critics.parameters()]
    state=m.precision.scalers["critic"].state_dict();state["scale"]=16.
    m.precision.scalers["critic"].load_state_dict(state)
    handle=next(m.critics.parameters()).register_hook(lambda g:torch.full_like(g,float('inf')))
    try:out=m.update(_batch())
    finally:handle.remove()
    assert m.precision.counts['critic']['skipped']==1
    assert m.updates==0 and m.actor_updates==0
    assert m.precision.counts['actor']['attempted']==0
    assert all(torch.equal(p,q) for p,q in zip(m.target_critics.parameters(),before))
    assert out.get('critic_gradient_clipped',0.)==0.
    m.update(_batch());assert m.updates==1

@pytest.mark.parametrize('algorithm,cls',[('matd3',MATD3),('masac',MASAC)])
def test_skipped_actor_cannot_advance_alpha_or_actor_clock(algorithm,cls):
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config(algorithm);c.runtime.amp_mode='fp16';m=cls(c,21,126)
    handle=next(m.actors.parameters()).register_hook(lambda g:torch.full_like(g,float('inf')))
    try:m.update_actor(_batch())
    finally:handle.remove()
    assert m.precision.counts['actor']['skipped']==1
    assert m.actor_updates==0
    if algorithm=='masac':assert m.precision.counts['alpha']['attempted']==0
