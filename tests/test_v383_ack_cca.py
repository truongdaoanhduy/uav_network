from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
import pytest
import warp as wp
from zhang_xue.gpu.kernels.mac_v67 import _busy_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67

@wp.kernel
def probe(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    s.now[e]=0
    s.direct_ack_end[e,1]=120
    s.dsdv_purge_due[e,1+3*d.n_radio]=1
    s.gain[e,1,0]=1.e-10
    out[e]=_busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state),d,e,0,0.1,3.e-11)

@pytest.mark.parametrize('power,expected',[(.1,0),(.5,1)])
def test_cca_sees_actual_direct_ack_power(power,expected):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,routing_profile='dsdv',device='cpu')
    n.dims.ack_tx_power_w=power
    out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(probe,dim=1,inputs=[n.state,n.dims,out],device='cpu')
    assert int(out.numpy()[0])==expected
