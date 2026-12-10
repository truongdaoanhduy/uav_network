"""Dead agents must not train actor or generate inf entropy via unbounded alpha."""
import numpy as np
import torch
from tests.test_v60_algorithm_smoke import _config,_batch
from uav_network.algorithms.masac.learner import MASAC


def test_all_inactive_actor_does_not_update_parameters_or_alpha():
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config('masac');c.network.power_control='learned'
    m=MASAC(c,21,126)
    batch=_batch();batch['observation'][:,:,9]=0
    before=[p.detach().clone() for p in m.actors.parameters()]
    res=m.update_actor(batch)
    after=[p.detach() for p in m.actors.parameters()]
    assert all(torch.equal(a,b) for a,b in zip(before,after))
    assert all(np.isfinite(float(x)) for x in res.values() if isinstance(x,(float,int,np.number)))


def test_extreme_alpha_does_not_overflow_actor_and_critic_cpu():
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config('masac');c.network.power_control='learned'
    m=MASAC(c,21,126)
    with torch.no_grad():
        m.log_alpha_continuous.fill_(120.)
        m.log_alpha_discrete.fill_(120.)
    b=_batch()
    actor=m.update_actor(b)
    critic=m.update_critic(b)
    assert m.log_alpha_continuous.abs().max()<=10
    assert m.log_alpha_discrete.abs().max()<=10
    assert all(np.isfinite(float(x)) for x in actor.values() if isinstance(x,(float,int,np.number)))
    assert all(np.isfinite(float(x)) for x in critic.values() if isinstance(x,(float,int,np.number)))


def test_all_dead_next_team_has_zero_soft_entropy_bonus(monkeypatch):
    from uav_network.algorithms.masac import learner
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config('masac')
    m=MASAC(c,21,126)
    for p in m.target_critics.parameters():p.data.zero_()
    b=_batch();b['next_observation'][:,:,9]=0
    observed=[]
    original=learner.soft_bellman_target
    def capture(reward,terminated,soft,gamma):
        observed.append(soft.detach().clone())
        return original(reward,terminated,soft,gamma)
    monkeypatch.setattr(learner,'soft_bellman_target',capture)
    m.update_critic(b)
    assert observed and all(torch.allclose(v,torch.zeros_like(v),atol=1e-6) for v in observed)
