"""Regularization and cached Adam moments cannot update exhausted actors."""
import pytest
import torch
from tests.test_v60_algorithm_smoke import _config,_batch
from uav_network.algorithms.matd3.learner import MATD3

@pytest.mark.parametrize('shared',[False,True])
def test_fully_dead_actor_batch_does_not_step_adam_or_actor_clock(shared):
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config('matd3');c.matd3.share_actor_parameters=shared;c.matd3.pre_tanh_reg=.001;c.matd3.actor_output_regularization=.001
    m=MATD3(c,21,126);b=_batch();m.update_actor(b)
    before=[p.detach().clone() for p in m.actors.parameters()];clock=m.actor_updates
    b['observation'][:,:,9]=0.
    out=m.update_actor(b)
    assert m.actor_updates==clock
    assert out.get('policy_updated',0.)==0.
    for p,q in zip(m.actors.parameters(),before):torch.testing.assert_close(p,q,rtol=0,atol=0)

def test_only_fully_dead_independent_actor_keeps_exact_optimizer_state():
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config('matd3');c.matd3.pre_tanh_reg=.001;c.matd3.actor_output_regularization=.001
    m=MATD3(c,21,126);b=_batch();m.update_actor(b)
    before=[p.detach().clone() for p in m.actors[0].parameters()]
    clocks=[m.actor_optimizers[0].state[p]['step'].clone() for p in m.actors[0].parameters()]
    b['observation'][:,0,9]=0.;m.update_actor(b)
    for p,q,t in zip(m.actors[0].parameters(),before,clocks):
        torch.testing.assert_close(p,q,rtol=0,atol=0)
        torch.testing.assert_close(m.actor_optimizers[0].state[p]['step'],t,rtol=0,atol=0)
