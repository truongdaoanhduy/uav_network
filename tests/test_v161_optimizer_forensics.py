"""Forensic gradient norms reflect actual backprop, never mutate any parameters."""
from __future__ import annotations
import math
from pathlib import Path
import pytest
import torch

from scripts.gpu.v161_optimizer_forensics import gradient_metrics

ROOT=Path(__file__).resolve().parents[1]


def _simple_model():
    from torch import nn
    class Simple:
        actors=nn.ModuleList([nn.Linear(2,1,bias=False)])
        critics_q1=nn.ModuleList([nn.Linear(2,1,bias=False)])
        critics_q2=nn.ModuleList([nn.Linear(2,1,bias=False)])
    return Simple()


def test_forensic_grad_norm_and_actor_delay_do_not_modify_any_gradients():
    model=_simple_model()
    with torch.no_grad():
        model.actors[0].weight.grad=torch.tensor([[3.,4.]])
        model.critics_q1[0].weight.grad=torch.tensor([[5.,12.]])
        model.critics_q2[0].weight.grad=torch.tensor([[8.,15.]])
    actor_grad=model.actors[0].weight.grad.clone()
    critic_grad=model.critics_q1[0].weight.grad.clone()
    met=gradient_metrics(model,actor_updated=False)
    assert met["critic_grad_norm_l2"]==pytest.approx(math.sqrt(13**2+17**2),rel=1e-6)
    assert met["actor_grad_updated"]==0
    assert "actor_grad_norm_l2" not in met
    met2=gradient_metrics(model,actor_updated=True)
    assert met2["actor_grad_norm_l2"]==pytest.approx(5.)
    assert met2["actor_grad_tensors"]==1.
    assert torch.equal(actor_grad,model.actors[0].weight.grad)
    assert torch.equal(critic_grad,model.critics_q1[0].weight.grad)


def test_forensic_real_masked_matd3_actor_delay_and_gradient_presence():
    from uav_network.algorithms.baselines.v147_masked_continuous import CanonicalContinuousMATD3
    from uav_network.algorithms.configuration.loader import load_learner_config
    torch.manual_seed(8)
    cfg=load_learner_config(ROOT/"configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml")
    cfg.world.num_uavs=2
    cfg.matd3.hidden_sizes=[16,16]
    model=CanonicalContinuousMATD3(cfg,553,1106,"cpu")
    obs=torch.randn(8,2,553);obs[:,:,9]=1.
    batch=dict(observation=obs,next_observation=obs.clone(),state=obs.reshape(8,-1),
       next_state=obs.reshape(8,-1),continuous=torch.randn(8,2,2).clamp(-1,1),
       reward=torch.randn(8),terminated=torch.zeros(8))
    first=model.update(batch)
    first_grads=gradient_metrics(model,actor_updated="actor_loss" in first)
    assert first_grads["critic_grad_norm_l2"]>0
    assert "actor_grad_norm_l2" not in first_grads
    second=model.update(batch)
    second_grads=gradient_metrics(model,actor_updated="actor_loss" in second)
    assert second_grads["critic_grad_norm_l2"]>0
    assert second_grads["actor_grad_norm_l2"]>0
