"""V344: joint nav/HELLO power/recipient hybrid MATD3 on actual Warp network."""
import numpy as np
import pytest
import torch
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from scripts.gpu.train_joint_hybrid_v344 import run_joint_cpu_v344


def _obs(batch=3):
    obs=torch.zeros(batch,6,95,dtype=torch.float32)
    obs[...,9]=1.
    obs[...,-8]=1. # SILENT
    obs[:,:,-1]=1.  # GCS
    obs[:,0,2]=.3
    return obs


def test_joint_hybrid_actor_output_mask_and_power_range():
    model=HybridMATD3V344(obs_dim=95,seed=44)
    obs=_obs()
    actions=model.act(obs,epsilon=.5)
    assert actions['continuous'].shape==(3,6,4)
    assert actions['destination'].shape==(3,6)
    assert actions['one_hot'].shape==(3,6,8)
    assert bool((actions['continuous'].abs()<=1.).all())
    assert bool(((actions['destination']==0)|(actions['destination']==7)).all())
    assert torch.all(actions['one_hot'].sum(-1)==1)
    assert torch.isfinite(actions['continuous']).all()
    for _ in range(20):
        masked=model.act(_obs(1),epsilon=1.)
        assert bool(((masked['destination']==0)|(masked['destination']==7)).all())


def test_destination_self_and_unknown_never_selected_even_exploring():
    model=HybridMATD3V344(obs_dim=95,seed=44)
    x=_obs(2)
    x[...,-8:]=0.
    x[...,-8]=1. # SILENT only
    for _ in range(4):
        actions=model.act(x,epsilon=1.)
        assert bool((actions['destination']==0).all())
    x[...,-8:]=0.
    x[...,-8]=1.;x[...,-1]=1.;x[:,0,-7]=1. # UAV0 is self: should reject even if host's mask is bad
    with pytest.raises(ValueError,match='self'):
        model.act(x,epsilon=0.)


def test_hybrid_ctde_twins_training_gumbel_masked_gradient_and_smoothing():
    model=HybridMATD3V344(obs_dim=95,seed=44)
    ob=_obs(4)
    a=model.act(ob,epsilon=.5)
    batch={'observation':ob,'next_observation':ob.clone(),
           'continuous':a['continuous'],'one_hot':a['one_hot'],
           'reward':torch.ones(4),'terminated':torch.zeros(4)}
    for i in range(4):
        result=model.update(batch)
        assert np.isfinite(result['critic_loss'])
    assert model.updates==4
    assert result['actor_loss'] is not None
    assert np.isfinite(result['actor_loss'])
    assert 0<=result['motion_tanh_saturation_fraction']<=1.
    assert len(model.critic1)==len(model.critic2)==6
    assert model.target_critic1 is not model.critic1


def test_real_warp_joint_navigation_hello_and_recipient_learning_cpu():
    record=run_joint_cpu_v344(envs=4,steps=9,seed=44,batch_size=8,learning_starts=2)
    assert record['action_schema']=='xy2+p_hello1+p_data1+dest8'
    assert record['actor_obs_dim']==95
    assert record['critic_state_dim']==570
    assert record['critic_joint_action_dim']==72
    assert record['training_updates']>=2
    assert record['actual_hello_packets']>0
    assert record['gcs_delivered']>=0
    assert record['peer_delivered']>=0
    assert record['app_action_counts']['non_silent']>0
    assert record['mean_hello_power_w']>=.025
    assert record['mean_hello_power_w']<=.5
    assert .025<=record['mean_data_power_w']<=.5
    assert record['learned_data_power']
    assert record['mac_overflow_worlds']==0
    assert record['losses_finite']
    assert record['actual_hello_packets']>0
    assert record['learned_data_power']
    assert not record['cuda_parity_tested']


def test_v344_discrete_recipient_head_receives_real_policy_gradient():
    """Sanity-check ST Gumbel path, not only loss: categorical rows must train."""
    model=HybridMATD3V344(obs_dim=95,seed=44)
    o=_obs(32)
    a=model.act(o,epsilon=.5)
    batch={'observation':o,'next_observation':o.clone(),
           'continuous':a['continuous'],'one_hot':a['one_hot'],
           'reward':torch.ones(32),'terminated':torch.zeros(32)}
    model.update(batch)
    model.update(batch) # delayed update fires
    for u in range(6):
        grad=model.actors[u][-1].weight.grad
        assert grad is not None
        assert float(grad[:4].abs().sum())>0., 'continuous XY/HELLO/DATA head got no gradient'
        assert float(grad[3].abs().sum())>0., 'P_DATA output row got no gradient'
        assert float(grad[4:].abs().sum())>0., 'categorical DATA recipient got no gradient'


def test_v344_replay_rejects_disallowed_peer_without_mask_bypass():
    model=HybridMATD3V344(obs_dim=95,seed=44)
    o=_obs(3)
    act=model.act(o,deterministic=True)
    # Onehot UAV1 at UAV0 even though only SILENT and GCS are allowed.
    bad=act['one_hot'].clone()
    bad[:,0,:]=0;bad[:,0,2]=1
    batch={'observation':o,'next_observation':o.clone(),
           'continuous':act['continuous'],'one_hot':bad,
           'reward':torch.ones(3),'terminated':torch.zeros(3)}
    with pytest.raises(ValueError,match='forbidden recipient'):
        model.update(batch)
