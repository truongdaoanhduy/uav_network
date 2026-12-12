"""D3-13 inactive RF kernels remain safe when called by legacy experiments."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.radio_listen_v345 import apply_radio_listen_energy_v345
from zhang_xue.gpu.kernels.ack_power_v373 import apply_ack_extra_energy_v373
from zhang_xue.gpu.kernels.hello_power_v337 import apply_hello_extra_energy_v337
from zhang_xue.gpu.kernels.data_power_v343 import apply_data_extra_energy_v343


def _state():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    b=wp.full((1,2),100.,dtype=wp.float32,device='cpu')
    c=wp.zeros((1,2),dtype=wp.float32,device='cpu')
    blocked=wp.zeros(1,dtype=wp.uint8,device='cpu')
    return n,b,c,blocked


def test_legacy_listen_depleted_radio_cannot_spend_or_revive():
    n,b,c,k=_state()
    n.dims.radio_listen_energy=1
    b.numpy()[0,0]=0.
    n.data['radio_alive'].numpy()[0,0]=1
    wp.launch(apply_radio_listen_energy_v345,(1,2),[n.state,b,c,k,1.,.2,.25],device='cpu')
    assert int(n.data['radio_alive'].numpy()[0,0])==0
    assert float(n.data['radio_listen_energy_j'].numpy()[0,0])==0.


def test_legacy_listen_uses_tx_union_not_additive_overlap():
    n,b,c,k=_state()
    n.data['tx_airtime'].numpy()[0,0]=200000
    n.data['tx_union_airtime_us_v388'].numpy()[0,0]=100000
    wp.launch(apply_radio_listen_energy_v345,(1,2),[n.state,b,c,k,1.,.2,.25],device='cpu')
    assert float(n.data['radio_listen_energy_j'].numpy()[0,0])==pytest.approx(.18,abs=1.e-5)


@pytest.mark.parametrize('kind',['hello','data','ack'])
def test_legacy_energy_dead_radio_cannot_take_negative_correction(kind):
    n,b,c,k=_state()
    n.data['radio_alive'].numpy()[0,0]=0
    c.numpy()[0,0]=.125
    if kind=='hello':
        n.data['hello_extra_energy_j'].numpy()[0,0]=-.5
        fn=apply_hello_extra_energy_v337;args=[n.state,b,c,k]
    elif kind=='data':
        n.data['data_extra_energy_j'].numpy()[0,0]=-.5
        fn=apply_data_extra_energy_v343;args=[n.state,b,c,k]
    else:
        n.data['tx_airtime'].numpy()[0,0]=1000
        fn=apply_ack_extra_energy_v373;args=[n.state,b,c,k,.025]
    wp.launch(fn,(1,1),args,device='cpu')
    assert float(b.numpy()[0,0])==100.
    assert float(c.numpy()[0,0])==0.
