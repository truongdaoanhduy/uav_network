"""Dead UAV input must not invalidate living siblings or advertise stale routes."""
import numpy as np
import pytest
import torch
import warp as wp
from tests.test_v418_verified_adapter_reset import adapter

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('kind',['xy_nan','route_99'])
def test_dead_action_is_ignored_without_rejecting_the_world(device,kind):
    env=adapter(device);w=env.world
    wp.to_torch(w.buffers['battery'])[0,0]=0.
    wp.to_torch(w.network.data['radio_alive'])[0,0]=0
    cont=torch.zeros(2,6,5,device=device)
    disc=torch.zeros(2,6,dtype=torch.long,device=device)
    if kind=='xy_nan':cont[0,0,0]=float('nan')
    else:disc[0,0]=99
    obs,_,_,_,_,info=env.step(cont,disc,auto_reset=False)
    assert info['overflow'][0]==0
    assert torch.isfinite(obs).all()
    assert info['alive_count'][0]==5

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_dead_route_features_are_zero_while_alive_blackout_route_is_preserved(device):
    env=adapter(device);w=env.world;n=w.network.data
    wp.to_torch(w.buffers['battery'])[0,0]=0.
    wp.to_torch(n['radio_alive'])[0,0]=0
    for u in [0,1]:
        wp.to_torch(n['route_hop'])[0,u,6]=6
        wp.to_torch(n['route_expiry'])[0,u,6]=int(wp.to_torch(n['now'])[0])+1_000_000
    w._observe()
    obs=env._read_obs()
    assert obs[0,0,9]==0.
    assert obs[0,0,10]==0.
    assert obs[0,0,13]==0.
    assert obs[0,1,10]==1.
