"""RED/GREEN: failed/overheard packets consume RX power even without successful decodes.

The RF airtime is a UNION of busy intervals per listener, not sum per signal.
"""
from zhang_xue.gpu.network_view_v411_source_overlap_energy_v384 import NV411_source_overlap_energy_v384_0,NV411_source_overlap_energy_v384_1,NV411_source_overlap_energy_v384_2
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX,SOURCE_CH_0
from zhang_xue.gpu.kernels.source_overlap_v383 import _source_overlap_energy_v384


@wp.kernel
def _rf_segment(s:NetworkBuffersV67,d:SimDimsV67,until_us:int):
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,wp.tid(),until_us,0.1,1.e-9)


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
