import pytest
import torch
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344

def batch():
    o=torch.zeros(2,6,95);o[...,9]=1;o[...,-8:]=1
    for i in range(6):o[:,i,-8+i+1]=0
    c=torch.zeros(2,6,4);c[...,2:]=-1;d=torch.zeros(2,6,8);d[...,0]=1
    return dict(observation=o,next_observation=o.clone(),continuous=c,one_hot=d,
                reward=torch.ones(2),terminated=torch.zeros(2))

@pytest.mark.parametrize('kind',['actor','critic'])
def test_nonfinite_gradients_never_reach_adam_or_target(kind):
    torch.set_num_threads(1)
    m=HybridMATD3V344(seed=44);m.updates=1
    module=m.actors[0] if kind=='actor' else m.critic1[0]
    before=[p.detach().clone() for p in module.parameters()]
    targets=[p.detach().clone() for p in m.target_actors.parameters()]
    next(module.parameters()).register_hook(lambda g:torch.full_like(g,float('nan')))
    with pytest.raises((RuntimeError,FloatingPointError),match='finite'):
        m.update(batch())
    for a,b in zip(module.parameters(),before):torch.testing.assert_close(a,b,rtol=0,atol=0)
    for a,b in zip(m.target_actors.parameters(),targets):torch.testing.assert_close(a,b,rtol=0,atol=0)

def test_replay_rejects_learned_power_outside_effective_cap():
    m=HybridMATD3V344(seed=44,max_learned_power_w=.1)
    with pytest.raises(ValueError,match='cap'):
        b=batch();b['continuous'][...,2:]=0
        m._validated(b)
