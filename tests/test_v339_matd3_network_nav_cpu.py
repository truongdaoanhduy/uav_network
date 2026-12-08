"""Short CPU MATD3 navigation with 85D HELLO-decoded peer obs, no oracle FoV."""

import torch
from scripts.gpu.train_network_nav_v339 import run_network_nav_cpu
from scripts.gpu.train_fullflow_v336 import LEARNER
from uav_network.algorithms.baselines.benchmarl_matd3_network85_v339 import BenchMARLMATD3Network85V339
from uav_network.algorithms.configuration.loader import load_learner_config


def test_network_observation_85d_is_valid_matd3_actor_and_twin_critic():
    config=load_learner_config(LEARNER)
    learner=BenchMARLMATD3Network85V339(config,observation_dim=85,state_dim=510,device='cpu')
    obs=torch.zeros((4,6,85),dtype=torch.float32)
    obs[...,9]=1.
    obs[...,-3:]=torch.tensor([1,1,0],dtype=torch.float32)
    action=learner.act_batch(obs,return_tensors=True)
    assert action.continuous.shape==(4,6,2)
    assert action.destination.shape==(4,6)
    assert torch.isfinite(action.continuous).all()
    batch={'observation':obs,'next_observation':obs,'state':obs.flatten(1),
           'next_state':obs.flatten(1),'continuous':action.continuous,
           'reward':torch.zeros(4),'terminated':torch.zeros(4)}
    out=learner.update(batch)
    assert torch.isfinite(torch.tensor(out['critic_loss']))
    out=learner.update(batch)
    assert 'actor_loss' in out and 'motion_pre_tanh_abs_mean' in out


def test_v339_matd3_motion_and_hello110_data_really_coexist():
    record=run_network_nav_cpu(envs=4,steps=7,seed=44,batch_size=8,learning_starts=2)
    assert record['actor_obs_dim']==85
    assert record['critic_state_dim']==510
    assert record['navigation_matd3_updates']>=2
    assert record['gcs_delivered']>0
    assert record['hello_transmitted_bytes']==110
    assert record['active_neighbor_records']>0
    assert record['overflow_worlds']==0
    assert record['checks']['finite_losses']
    assert not record['cuda_parity_tested']
