"""G05: CCA must listen to chosen FIFO/priority MAC packet, even without HELLO.

Test the REAL Warp _busy_v67, not a local reimplementation. Expected selector
priority is taken from _select_routable_slot_v67 in events_v67.py.
"""
from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.mac_v67 import _busy_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX,PKT_DATA,PKT_E2E_ACK,NEVER_US


@wp.kernel
def g05_probe_channel(s:NetworkBuffersV67,d:SimDimsV67,
                      condition:int, out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    s.now[e]=100
    s.hello_pending[e,0]=wp.uint8(0)
    s.q_count[e,0]=wp.uint8(2)
    s.active_slot[e,0]=wp.int16(-1)
    s.q_order[e,0,0]=wp.uint8(0)
    s.q_order[e,0,1]=wp.uint8(1)
    for k in range(2):
        s.q_used[e,0,k]=wp.uint8(1)
        s.q_arrival[e,0,k]=1+k
        s.q_expiry[e,0,k]=NEVER_US
        s.q_expiry[e,0,k+d.q_cap]=0
        s.q_dst[e,0,k]=wp.int8(2)
        s.q_type[e,0,k]=wp.uint8(PKT_DATA)
    # First packet in channel 1, later candidate in channel 11.
    s.q_expiry[e,0,0+2*d.q_cap]=1
    s.q_expiry[e,0,1+2*d.q_cap]=11
    s.route_hop[e,0,2]=wp.int8(2)
    s.route_expiry[e,0,2]=NEVER_US
    if condition==0:
        # E2E_ACK has selector priority over earlier DATA.
        s.q_type[e,0,1]=wp.uint8(PKT_E2E_ACK)
    elif condition==1:
        # DSDV waiting-list packet should not claim channel.
        s.q_expiry[e,0,0+d.q_cap]=500
    elif condition==3:
        # MAC retry must keep its original packet, ahead of new ACK.
        s.q_type[e,0,1]=wp.uint8(PKT_E2E_ACK)
        s.retries[e,0]=wp.uint8(1)
        s.active_slot[e,0]=wp.int16(0)
    # condition 2: normal FIFO, older DATA channel 1 is chosen.
    s.state[e,1]=wp.int8(ST_TX)
    s.frame_tx_power[e,1]=.5
    s.dsdv_purge_due[e,1+2*d.n_radio]=1
    s.gain[e,1,0]=5e-10
    out[e]=_busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state),d,e,0,.1,6.30957344e-12)


@pytest.mark.parametrize('condition,expected_busy',[(0,0),(1,0),(2,1),(3,1)])
def test_dsdv_cca_uses_prioritized_not_first_arrival_channel(condition,expected_busy):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
       routing_profile='dsdv',source_multichannel=True,q_cap=8)
    out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(g05_probe_channel,dim=1,inputs=[net.state,net.dims,condition,out],device='cpu')
    assert int(out.numpy()[0])==expected_busy
