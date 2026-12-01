"""V196 BMM six independent twin critics preserve critic gradients, mask dead UAVs."""
import math
from pathlib import Path
import pytest
import torch
from torch import nn
from uav_network.algorithms.configuration.loader import load_learner_config
from scripts.gpu.v192_shared_actor import SharedActorMATD3,SharedActorMASAC
from scripts.gpu.v196_batched_critics import (SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC,batched_ensemble_forward,polyak_foreach)


def cfg():
 c=load_learner_config(Path(__file__).resolve().parents[1]/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')
 c.matd3.hidden_sizes=[16,16];c.masac.hidden_sizes=[16,16]
 return c


def batch(alive=True):
 torch.manual_seed(44)
 x=torch.randn(5,6,553)*.1
 x[:,:,9]=1. if alive else 0.
 nx=torch.randn(5,6,553)*.08;nx[:,:,9]=float(alive)
 return dict(observation=x,next_observation=nx,state=x.reshape(5,-1),next_state=nx.reshape(5,-1),
             continuous=torch.rand(5,6,2)*.2,reward=torch.tensor([1.,.2,-.4,0.,.3]),
             terminated=torch.zeros(5))


def test_bmm_forward_and_gradient_equal_six_separate_critics():
 torch.manual_seed(12)
 original=nn.ModuleList([nn.Sequential(nn.Linear(31,10),nn.ReLU(),nn.Linear(10,1)) for _ in range(6)])
 import copy
 batched=copy.deepcopy(original)
 x=torch.randn(6,12,31)
 ref=torch.stack([m(x[i]).squeeze(-1) for i,m in enumerate(original)])
 actual=batched_ensemble_forward(batched,x)
 torch.testing.assert_close(actual,ref,rtol=1e-5,atol=1e-6)
 (ref.square().sum()).backward()
 (actual.square().sum()).backward()
 for a,b in zip(original.parameters(),batched.parameters()):
  torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=1e-6)


def test_polyak_foreach_trajectory_matches_scalar_reference():
 torch.manual_seed(3)
 a=nn.Linear(7,4);b=nn.Linear(7,4)
 import copy
 c=copy.deepcopy(b)
 with torch.no_grad():
  for p,q in zip(a.parameters(),c.parameters()):q.mul_(.97).add_(p,alpha=.03)
  polyak_foreach(a,b,.03)
 for x,y in zip(b.parameters(),c.parameters()):torch.testing.assert_close(x,y,rtol=2e-6,atol=1e-7)


@pytest.mark.parametrize('base,optimized',[(SharedActorMATD3,SharedActorBatchedCriticMATD3),
                                           (SharedActorMASAC,SharedActorBatchedCriticMASAC)])
def test_bmm_critic_has_six_independent_parameter_sets(base,optimized):
 torch.manual_seed(99)
 m=optimized(cfg(),553,3318,'cpu')
 assert len(set(map(id,m.critics_q1)))==6
 assert len(set(map(id,m.critics_q2)))==6
 assert len(m.critic_opts)==6
 assert len(m.actor_opts)==1
 assert len(set(map(id,m.actors)))==1
 before={n:p.clone() for n,p in m.critics_q1[0].named_parameters()}
 torch.manual_seed(10)
 result=m.update(batch())
 assert math.isfinite(result['critic_loss'])
 assert any(not torch.equal(before[n],p) for n,p in m.critics_q1[0].named_parameters())


@pytest.mark.parametrize('model', [SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC])
def test_all_dead_actor_weights_and_alpha_do_not_update(model):
 torch.manual_seed(56)
 learner=model(cfg(),553,3318,'cpu')
 before=[p.detach().clone() for p in learner.actors.parameters()]
 before_alpha=learner.log_alpha.detach().clone() if hasattr(learner,'log_alpha') else None
 data=batch(alive=False)
 for _ in range(2 if model is SharedActorBatchedCriticMATD3 else 1):
  out=learner.update(data)
 assert out['actor_skipped_all_dead']==1.
 assert all(torch.equal(p,q) for p,q in zip(learner.actors.parameters(),before))
 if before_alpha is not None:assert torch.equal(learner.log_alpha.detach(),before_alpha)


@pytest.mark.parametrize('model', [SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC])
def test_mixed_alive_actor_updates_and_checkpoint_roundtrip(model,tmp_path):
 torch.manual_seed(88)
 learner=model(cfg(),553,3318,'cpu')
 data=batch(alive=True)
 data['observation'][0,:,9]=0.
 data['observation'][1,3:,9]=0.
 before=[p.detach().clone() for p in learner.actors.parameters()]
 for _ in range(2 if model is SharedActorBatchedCriticMATD3 else 1):out=learner.update(data)
 assert 'actor_loss' in out
 assert all(math.isfinite(v) for v in out.values())
 assert any(not torch.equal(p,q) for p,q in zip(learner.actors.parameters(),before))
 ck=tmp_path/'m.pt';learner.save(ck)
 restored=model.load(ck,'cpu')
 obs=batch()['observation']
 torch.testing.assert_close(learner.act_batch(obs,deterministic=True,return_tensors=True).continuous,
                            restored.act_batch(obs,deterministic=True,return_tensors=True).continuous,rtol=0,atol=0)
