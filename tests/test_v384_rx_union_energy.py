"""RED/GREEN: failed/overheard packets consume RX power even without successful decodes.

The RF airtime is a UNION of busy intervals per listener, not sum per signal.
"""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX,SOURCE_CH_0
from zhang_xue.gpu.kernels.source_overlap_v383 import _source_overlap_energy_v384


@wp.kernel
def _rf_segment(s:NetworkBuffersV67,d:SimDimsV67,until_us:int):
    _source_overlap_energy_v384(s,d,wp.tid(),until_us,0.1,1.e-9)


def _world(n_tx):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=n_tx+1,grid_w=2,q_cap=8,
        routing_profile='dsdv',source_multichannel=True,device='cpu')
    s=n.data
    n.dims.radio_listen_energy=1
    rx=n_tx
    gain=np.zeros((1,n_tx+2,n_tx+2),np.float32)
    for j in range(n_tx):gain[0,j,rx]=1.e-6
    n.set_channel_gain(gain)
    status=s['state'].numpy()
    for j in range(n_tx):status[0,j]=ST_TX
    wp.copy(s['state'],wp.array(status,dtype=wp.int8,device='cpu'))
    channel=s['dsdv_purge_due'].numpy()
    for j in range(n_tx):channel[0,j+2*n.dims.n_radio]=SOURCE_CH_0
    wp.copy(s['dsdv_purge_due'],wp.array(channel,dtype=wp.int32,device='cpu'))
    return n,rx


@pytest.mark.parametrize('senders',[1,2])
def test_busy_receiver_union_airtime_includes_undecodable_overhearing(senders):
    n,rx=_world(senders)
    assert int(n.data['rx_decoded_airtime_us'].numpy()[0,rx])==0
    wp.launch(_rf_segment,dim=1,inputs=[n.state,n.dims,1000],device='cpu')
    assert int(n.data['rx_decoded_airtime_us'].numpy()[0,rx])==1000
    # TX radios consume TX energy; they may not also debit RX energy.
    assert np.all(n.data['rx_decoded_airtime_us'].numpy()[0,:senders]==0)


def test_two_adjacent_phy_slices_count_one_union_interval():
    n,rx=_world(1)
    wp.launch(_rf_segment,dim=1,inputs=[n.state,n.dims,500],device='cpu')
    wp.launch(_rf_segment,dim=1,inputs=[n.state,n.dims,1000],device='cpu')
    assert int(n.data['rx_decoded_airtime_us'].numpy()[0,rx])==1000
