"""V348 red/green verification: inactive categorical gradients, atomic radio step,
no redundant recipient-state recomputation, source-ABI validation and reset.
"""
import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
from scripts.gpu.recipient_world_v341 import recipient_mask_v341
from uav_network.algorithms.baselines.hybrid_matd3_v342 import HybridMATD3V342
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344


def _obs(dim, b=8):
    x=torch.zeros(b,6,dim)
    x[...,9]=1.
    x[...,-8]=1.
    x[...,-1]=1.
    return x


@pytest.mark.parametrize('cls,dim,cont',[(HybridMATD3V342,93,3),(HybridMATD3V344,95,4)])
def test_inactive_uav_categorical_actor_gradient_must_be_zero(cls,dim,cont):
    model=cls(obs_dim=dim,seed=44)
    x=_obs(dim)
    x[:,0,9]=0.  # SOC=0: actor outputs forced SILENT; logits irrelevant
    a=model.act(x,epsilon=0.,noise_std=0.)
    assert bool((a['destination'][:,0]==0).all())
    batch={'observation':x,'next_observation':x,
           'continuous':a['continuous'],'one_hot':a['one_hot'],
           'reward':torch.ones(x.shape[0]),'terminated':torch.zeros(x.shape[0])}
    model.update(batch)
    model.update(batch)  # delayed policy update
    grad_inactive=model.actors[0][-1].weight.grad
    grad_active=model.actors[1][-1].weight.grad[cont:]
    assert grad_inactive is None, 'dead UAV should skip actor optimization entirely'
    assert float(grad_active.abs().sum())>0.,'alive UAV categorical learning was disabled'


@pytest.mark.parametrize('bad_input', ['xy_shape','dest_shape','xy_nan','dest_8','xy_wrong_dtype','dest_wrong_dtype'])
def test_failed_radio_action_must_leave_both_radio_settings_and_clock_unchanged(bad_input):
    world=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    if bad_input=='xy_shape':xy=wp.zeros((1,6,3),dtype=wp.float32,device='cpu')
    if bad_input=='dest_shape':dest=wp.zeros((1,6,2),dtype=wp.int32,device='cpu')
    if bad_input=='xy_nan':wp.to_torch(xy)[0,0,0]=float('nan')
    if bad_input=='dest_8':wp.to_torch(dest)[0,0]=8
    if bad_input=='xy_wrong_dtype':xy=wp.zeros((1,6,2),dtype=wp.int32,device='cpu')
    if bad_input=='dest_wrong_dtype':dest=wp.zeros((1,6),dtype=wp.float32,device='cpu')
    hello=torch.full((1,6),.2)
    data=torch.full((1,6),.5)
    net=world.network.data
    before={name:net[name].numpy().copy() for name in ('hello_power_setting','data_power_setting','now','overflow')}
    with pytest.raises((ValueError,TypeError),match='action|shape|dtype|destination|finite'):
        world.step_radio_power(xy,dest,hello,data)
    for name,was in before.items():
        np.testing.assert_array_equal(net[name].numpy(),was,
          err_msg=f'{name} changed despite malformed control')


def test_real_sensing_already_refreshes_mask_so_no_second_ledger_scan():
    world=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    silent=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    power=torch.full((1,6),.1)
    world.step_radio_power(xy,silent,power,power)
    before=world.network.data['dirty_dest'].numpy().copy()
    seen=[]
    original=world._launch
    def recorded(kernel,dim,args):
        seen.append(getattr(kernel,'key',str(kernel)))
        return original(kernel,dim,args)
    world._launch=recorded
    mask=recipient_mask_v341(world)
    after=world.network.data['dirty_dest'].numpy().copy()
    np.testing.assert_array_equal(after,before)
    assert bool(mask[...,7].any())
    assert not any('compute_dirty_dest' in name for name in seen), \
        'V347 added redundant full-ledger scan on every Actor observation'


@pytest.mark.parametrize('name,value',[
    ('UAV_V215_DISK_MODE','garbage'),
    ('UAV_V215_DISK_PENALTY_WEIGHT','inf'),
    ('UAV_V215_DISK_PENALTY_SQUARED','yes'),
    ('UAV_V218_ACCEL_MODE','4'),
])
def test_invalid_runtime_ablation_rejected_before_radio_power_mutation(monkeypatch,name,value):
    world=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    monkeypatch.setenv(name,value)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    net=world.network.data
    prev={key:net[key].numpy().copy() for key in ('hello_power_setting','data_power_setting','now')}
    with pytest.raises(ValueError):
        world.step_radio_power(xy,dest,torch.full((1,6),.5),torch.full((1,6),.5))
    for key,arr in prev.items():np.testing.assert_array_equal(net[key].numpy(),arr)


@pytest.mark.parametrize('cls,dim',[(HybridMATD3V342,93),(HybridMATD3V344,95)])
def test_dead_actor_is_not_advanced_by_adam_momentum(cls,dim):
    """Even zero gradients can move Adam parameters due to saved momentum."""
    model=cls(obs_dim=dim,seed=44)
    active_obs=_obs(dim)
    active_action=model.act(active_obs,epsilon=0.,noise_std=0.)
    def batch(o,a):
        return {'observation':o,'next_observation':o,
                'continuous':a['continuous'],'one_hot':a['one_hot'],
                'reward':torch.ones(o.shape[0]),'terminated':torch.zeros(o.shape[0])}
    model.update(batch(active_obs,active_action))
    model.update(batch(active_obs,active_action))
    before=[p.detach().clone() for p in model.actors[0].parameters()]
    dead=active_obs.clone();dead[:,0,9]=0.
    silent=model.act(dead,epsilon=0.,noise_std=0.)
    model.update(batch(dead,silent))
    model.update(batch(dead,silent))
    for a,b in zip(model.actors[0].parameters(),before):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
