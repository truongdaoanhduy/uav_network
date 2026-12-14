"""A corrupt radio request rejects a whole environment before any debit."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.ack_power_v373 import apply_ack_extra_energy_v373
from zhang_xue.gpu.kernels.radio_listen_v345 import apply_radio_listen_energy_v345

@pytest.mark.parametrize('kind',['ack','listen'])
@pytest.mark.parametrize('existing_fault',[False,True])
def test_legacy_radio_fault_keeps_all_sibling_batteries(kind,existing_fault):
    n=WarpCompressedRadioNetworkV67(2,num_uavs=6,device='cpu')
    battery=wp.full((2,6),100.,dtype=wp.float32,device='cpu')
    comp=wp.zeros((2,6),dtype=wp.float32,device='cpu')
    blocked=wp.zeros(2,dtype=wp.uint8,device='cpu')
    n.data['tx_airtime'].fill_(1000)
    n.data['tx_union_airtime_us_v388'].fill_(1000)
    if existing_fault:
        arr=n.data['overflow'].numpy();arr[0]=1;n.data['overflow'].assign(arr)
    else:
        key='hello_tx_airtime_us' if kind=='ack' else 'tx_union_airtime_us_v388'
        arr=n.data[key].numpy();arr[0,5]=2000 if kind=='ack' else 2000000
        n.data[key].assign(arr)
    fn=apply_ack_extra_energy_v373 if kind=='ack' else apply_radio_listen_energy_v345
    tail=[.5] if kind=='ack' else [1.,.2,.5]
    wp.launch(fn,(2,6),[n.state,battery,comp,blocked,*tail],device='cpu')
    np.testing.assert_array_equal(battery.numpy()[0],100.)
    assert int(n.data['overflow'].numpy()[0])!=0
    assert np.all(battery.numpy()[1]<100.)
