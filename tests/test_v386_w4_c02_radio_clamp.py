"""W4-C02: physically available battery is the exact debit, including listening."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.radio_energy_v383 import debit_actual_radio_v383


def test_radio_listen_j_cannot_exceed_funded_radio_debit():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device='cpu',routing_profile='dsdv')
    n.dims.radio_listen_energy=1
    n.data['radio_alive'].fill_(1)
    n.data['tx_airtime'].fill_(400_000)
    n.data['tx_union_airtime_us_v388'].fill_(400_000)  # One non-overlapping main TX interval.
    n.data['hello_tx_airtime_us'].fill_(400_000)
    n.data['rx_decoded_airtime_us'].fill_(250_000)
    battery=wp.full((1,3),0.05,dtype=wp.float32,device='cpu')
    comp=wp.zeros_like(battery)
    actual=wp.zeros_like(battery)
    blocked=wp.zeros((1,),dtype=wp.uint8,device='cpu')
    wp.launch(debit_actual_radio_v383,dim=(1,3),inputs=[n.state,n.dims,battery,comp,blocked,actual,1.,1.,.2,.4],device='cpu')
    a=actual.numpy();listen=n.data['radio_listen_energy_j'].numpy()
    np.testing.assert_allclose(a,0.05,atol=1.e-6)
    assert (listen>=0.).all() and (listen<=a+1.e-6).all()
    # Pro-rata energy fraction: TX=0.4J; listen=.6*.2+.25*.2=.17J
    np.testing.assert_allclose(listen,a*(.17/.57),rtol=1e-5)
    np.testing.assert_allclose(battery.numpy(),0.,atol=1.e-6)
    assert n.data['overflow'].numpy()[0]==0
