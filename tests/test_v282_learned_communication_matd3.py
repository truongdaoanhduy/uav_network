"""Separate hybrid MATD3: Zhang native-cell DS+XY and RL communication mask."""
import numpy as np
import pytest
import torch
from uav_network.algorithms.configuration.loader import load_learner_config
from uav_network.algorithms.core.action_types import Action
from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import Zhang55LearnedCommMATD3

CFG='configs/learners/v85_canonical_matd3_masac_baseline.yaml'


def make_obs(batch=48):
    x=torch.randn((batch,6,55))*0.15
    x[...,4]=1.; x[...,9]=1.; x[...,-3:]=torch.tensor([1.,1.,0.])
    x[0::3,:,-2]=0. # some clients only SILENT legal
    return x


def test_local_mask_only_selects_legal_GCS_or_SILENT_and_has_exploration():
    cfg=load_learner_config(CFG)
    model=Zhang55LearnedCommMATD3(cfg,55,330,device='cpu')
    x=make_obs()
    assert model.comm_disc_dim==3
    torch.manual_seed(44)
    sampled=model.act_batch(x,return_tensors=True)
    assert sampled.continuous.shape==(48,6,2)
    assert sampled.destination.shape==(48,6)
    assert sampled.destination.dtype==torch.long
    assert ((sampled.destination==0)|(sampled.destination==1)).all()
    assert (sampled.destination[0::3]==0).all()
    deterministic=model.act_batch(x,deterministic=True,return_tensors=True)
    assert (deterministic.destination[0::3]==0).all()
    assert ((sampled.destination[1::3]==0).any() and (sampled.destination[1::3]==1).any())
    # PEER legal is optional, but must become a third trainable decision when on.
    x[...,-1]=1.
    with torch.no_grad():
        for actor in model.actors:
            actor[-1].bias[4] = 15.
    peer=model.act_batch(x,deterministic=True,return_tensors=True)
    assert (peer.destination==2).all()


def test_learning_updates_comm_head_with_replay_destination_and_checkpoint(tmp_path):
    cfg=load_learner_config(CFG)
    torch.manual_seed(44)
    model=Zhang55LearnedCommMATD3(cfg,55,330,device='cpu')
    obs=make_obs(64)
    batch=dict(observation=obs,next_observation=make_obs(64),
               state=obs.reshape(64,-1),next_state=make_obs(64).reshape(64,-1),
               continuous=torch.randn(64,6,2).clamp(-1,1),
               destination=torch.where(obs[...,-2]>0.5,torch.randint(0,2,(64,6)),torch.zeros((64,6),dtype=torch.long)),
               reward=torch.randn(64)*0.1,terminated=torch.zeros(64))
    head_before=model.actors[0][-1].weight.detach().clone()
    assert 'critic_loss' in model.update(batch)
    metrics=model.update(batch)
    assert np.isfinite(metrics['actor_loss'])
    assert metrics['comm_head_gradient_norm']>0
    assert 0 <= metrics['motion_saturation_fraction'] <= 1
    assert 0 <= metrics['legal_comm_fraction_GCS'] <= 1
    assert 0 <= metrics['legal_comm_fraction_PEER'] <= 1
    assert not torch.equal(model.actors[0][-1].weight[2:].detach(),head_before[2:])
    p=tmp_path/'hybrid.pt';model.save(p)
    loaded=Zhang55LearnedCommMATD3.load(p,device='cpu')
    a=model.act_batch(obs,deterministic=True,return_tensors=True)
    b=loaded.act_batch(obs,deterministic=True,return_tensors=True)
    assert torch.equal(a.destination,b.destination)
    torch.testing.assert_close(a.continuous,b.continuous)
    assert model.critics_q1[0][0].in_features==360 # [6*55] + 6*(2XY+3 comm)


def test_learner_refuses_wrong_observation_dim():
    cfg=load_learner_config(CFG)
    with pytest.raises(ValueError,match='55'):
        Zhang55LearnedCommMATD3(cfg,353,2118,device='cpu')
