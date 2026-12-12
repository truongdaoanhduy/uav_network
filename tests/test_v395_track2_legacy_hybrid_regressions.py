"""Track2 T2-13 & T2-24: active legacy V344 must not silently regress."""
import torch
import torch.nn.functional as F
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344


def batch_for_hybrid(m):
    o=torch.zeros(3,6,95);o[...,9]=1.;o[...,87]=1.;o[...,94]=1.
    for i in range(6):o[:,i,88+i]=0.
    a=m.act(o,deterministic=True)
    return {'observation':o,'next_observation':o.clone(),
            'continuous':a['continuous'],'one_hot':a['one_hot'],
            'reward':torch.ones(3),'terminated':torch.zeros(3)}


def test_t2_24_original_v344_does_not_reseed_external_pytorch_rng():
    torch.manual_seed(9001)
    before=torch.random.get_rng_state().clone()
    a=HybridMATD3V344(obs_dim=95,seed=44)
    assert torch.equal(torch.random.get_rng_state(),before), 'Constructor must not mutate caller RNG'
    b=HybridMATD3V344(obs_dim=95,seed=44)
    for p,q in zip(a.actors.parameters(),b.actors.parameters()):
        assert torch.equal(p,q),'fork_rng must still preserve seeded deterministic initialization'


def test_t2_13_original_v344_actor_must_mask_after_gumbel(monkeypatch):
    model=HybridMATD3V344(obs_dim=95,seed=44)
    b=batch_for_hybrid(model)
    def old_unsafe_gumbel(*args,**kwargs):
        raise AssertionError('T2-13 forbids F.gumbel_softmax after masking invalid logits')
    monkeypatch.setattr(F,'gumbel_softmax',old_unsafe_gumbel)
    assert model.update(b)['actor_loss'] is None
    assert model.update(b)['actor_loss'] is not None
