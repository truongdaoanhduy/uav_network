import pytest
import torch
from tests.test_v88_verified_extensions import _learner,_batch
from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_np,event_driven_comm_action_torch

@pytest.mark.parametrize('algorithm',['matd3','masac'])
def test_dead_agents_emit_silent_and_do_not_step_actor_or_alpha(algorithm):
    torch.set_num_threads(1);torch.manual_seed(44)
    m=_learner(algorithm);b=_batch()
    m.update(b);m.update(b)
    actors=[p.detach().clone() for p in m.actors.parameters()]
    alpha=m.log_alpha.detach().clone() if algorithm=='masac' else None
    b['observation'][:,:,9]=0;b['next_observation'][:,:,9]=0
    b['observation'][...,-3:]=1
    action=m.act_batch(b['observation'],deterministic=True,return_tensors=True)
    assert (action.destination==0).all()
    assert not event_driven_comm_action_np(b['observation'].numpy()).any()
    assert not event_driven_comm_action_torch(b['observation']).any()
    m.update(b);m.update(b)
    for a,v in zip(m.actors.parameters(),actors):torch.testing.assert_close(a,v,rtol=0,atol=0)
    if alpha is not None:torch.testing.assert_close(m.log_alpha,alpha,rtol=0,atol=0)
