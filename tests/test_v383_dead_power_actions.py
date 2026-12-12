import pytest
import torch
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344

@pytest.mark.parametrize('fixed',[False,True])
def test_exhausted_actor_and_bellman_target_use_same_minimum_rf_coordinates(fixed):
    kw=dict(obs_dim=90,seed=44)
    if fixed:kw.update(fixed_hello_power_w=.1,fixed_data_power_w=.1)
    m=HybridMATD3V344(**kw)
    obs=torch.zeros(2,6,90);obs[...,9]=1.;obs[...,-8:]=1.
    for u in range(6):obs[:,u,-8+u+1]=0.
    obs[:,0,9]=0.
    a=m.act(obs,deterministic=True)
    assert (a['continuous'][:,0,:2]==0).all()
    assert (a['continuous'][:,0,2:]==-1).all()
    assert (a['destination'][:,0]==0).all()
    target=m._target_actions(obs)
    assert (target[:,0,:2]==0).all()
    assert (target[:,0,2:4]==-1).all()
    batch=dict(observation=obs,next_observation=obs,continuous=a['continuous'],
        one_hot=a['one_hot'],reward=torch.ones(2),terminated=torch.zeros(2))
    assert torch.isfinite(torch.tensor(m.update(batch)['critic_loss']))
