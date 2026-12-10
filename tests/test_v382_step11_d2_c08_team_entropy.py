"""D2-C08: Team-Q soft Bellman objective requires SUM across independent agents."""
import torch
from uav_network.algorithms.baselines.vanilla_masac import (
    _joint_entropy_term_v382, VanillaMASAC)


def test_joint_entropy_matches_log_of_factorized_policy():
    c=torch.tensor([[.5,.5,.5],[1.,2.,3.]],requires_grad=True)
    d=torch.tensor([[1.,1.,1.],[.5,1.,1.5]],requires_grad=True)
    out=_joint_entropy_term_v382(c,d,torch.tensor(2.),torch.tensor(.5))
    expected=(2*c-.5*d).sum(-1,keepdim=True)
    assert out.shape==(2,1)
    torch.testing.assert_close(out,expected)
    out.sum().backward()
    torch.testing.assert_close(c.grad,torch.full_like(c,2.))
    torch.testing.assert_close(d.grad,torch.full_like(d,-.5))
    assert float(out[0,0])==1.5 # old mean would give .5


def test_masac_one_update_still_finite_with_two_agents():
    m=VanillaMASAC(obs_dim=3,state_dim=5,num_agents=2,cont_dim=2,
                  disc_dim=3,hidden_sizes=(16,16),device='cpu')
    b=4
    x={
      'obs':torch.zeros(b,2,3),
      'next_obs':torch.zeros(b,2,3),
      'state':torch.zeros(b,5),
      'next_state':torch.zeros(b,5),
      'act_cont':torch.zeros(b,2,2),
      'act_disc':torch.nn.functional.one_hot(torch.zeros(b,2,dtype=torch.long),3).float(),
      'rewards':torch.ones(b,1),
      'dones':torch.zeros(b,1),
      'mask':torch.ones(b,2,3,dtype=torch.bool),
      'next_mask':torch.ones(b,2,3,dtype=torch.bool),
    }
    y=m.update(x)
    for key in ('critic_loss','actor_loss','alpha_c','alpha_d'):
        assert torch.isfinite(torch.tensor(y[key])),(key,y)
