"""Gate 01: radio action-ingress schema + atomic rejection, only V343 wrapper.

No PHY, MAC, routing, learner, or mission-science assertions here.
"""
import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.data_power_world_v343 import make_data_power_world_v343


@pytest.mark.parametrize('power_channel', ['hello', 'data'])
@pytest.mark.parametrize('dtype', [torch.float16, torch.float64, torch.bfloat16])
def test_non_fp32_power_is_rejected_atomically(power_channel, dtype):
    world=make_data_power_world_v343(envs=1,seed=44)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    hello=torch.full((1,6),.2,dtype=torch.float32)
    data=torch.full((1,6),.3,dtype=torch.float32)
    if power_channel=='hello':
        hello=hello.to(dtype)
    else:
        data=data.to(dtype)
    before={name:world.network.data[name].numpy().copy()
            for name in ('now','hello_power_setting','data_power_setting','overflow')}
    with pytest.raises(ValueError,match='float32'):
        world.step_radio_power(xy,dest,hello,data)
    for name,actual in before.items():
        np.testing.assert_array_equal(world.network.data[name].numpy(),actual,
                                      err_msg=f'{name} mutated after invalid {power_channel} dtype')


def test_float32_ingress_success_commits_both_powers_and_gcs_fixed():
    world=make_data_power_world_v343(envs=1,seed=44)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    world.step_radio_power(xy,dest,torch.full((1,6),.2),torch.full((1,6),.3))
    assert float(world.network.data['hello_power_setting'].numpy()[0,0])==pytest.approx(.2)
    assert float(world.network.data['data_power_setting'].numpy()[0,0])==pytest.approx(.3)
    assert float(world.network.data['hello_power_setting'].numpy()[0,6])==pytest.approx(.1)
    assert float(world.network.data['data_power_setting'].numpy()[0,6])==pytest.approx(.1)
    assert int(world.network.data['now'].numpy()[0])>0


@pytest.mark.parametrize('channel,value',[
    ('hello',float('nan')),
    ('hello',.024),
    ('data',float('inf')),
    ('data',.501),
])
def test_nonfinite_or_out_of_range_power_rejected_without_mutation(channel,value):
    world=make_data_power_world_v343(envs=1,seed=44)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    hello=torch.full((1,6),.2)
    data=torch.full((1,6),.3)
    (hello if channel=='hello' else data)[0,0]=value
    before={name:world.network.data[name].numpy().copy()
            for name in ('now','hello_power_setting','data_power_setting','overflow')}
    with pytest.raises(ValueError,match='power|DATA|HELLO'):
        world.step_radio_power(xy,dest,hello,data)
    for name,actual in before.items():
        np.testing.assert_array_equal(world.network.data[name].numpy(),actual)


@pytest.mark.parametrize('edge', [.025, .5])
def test_fp32_power_endpoints_are_accepted(edge):
    world=make_data_power_world_v343(envs=1,seed=44)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    p=torch.full((1,6),edge,dtype=torch.float32)
    world.step_radio_power(xy,dest,p,p)
    for name in ('hello_power_setting','data_power_setting'):
        assert float(world.network.data[name].numpy()[0,0])==pytest.approx(edge,abs=1e-7)
