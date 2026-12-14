from zhang_xue.gpu.network_view_v418_handle_hello_v67 import NV418_handle_hello_v67_0,NV418_handle_hello_v67_1
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67
from zhang_xue.gpu.kernels.mac_v67 import _handle_hello_v67

@wp.kernel
def receive(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid();_handle_hello_v67(NV418_handle_hello_v67_0(dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_last_nh=s.dsdv_last_nh,dsdv_seen_ids=s.dsdv_seen_ids,dsdv_trigger_rebroadcast=s.dsdv_trigger_rebroadcast,dsdv_trigger_rx=s.dsdv_trigger_rx,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_dv_dist=s.hello_dv_dist,hello_dv_hop=s.hello_dv_hop,hello_dv_mask=s.hello_dv_mask,hello_dv_seq=s.hello_dv_seq),NV418_handle_hello_v67_1(hello_pending=s.hello_pending,hello_rng=s.hello_rng,hello_rx_at_us=s.hello_rx_at_us,hello_rx_pose=s.hello_rx_pose,hello_rx_xyz=s.hello_rx_xyz,now=s.now,overflow=s.overflow,radio_alive=s.radio_alive,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz,stats_control_generated_v312=s.stats_control_generated_v312,tx_arrival_next=s.tx_arrival_next),d,e,0,1)

@pytest.mark.parametrize('stored,fresh,accepted',[(20,20,False),(20,19,False),(20,21,True),(65535,0,True)])
def test_rejected_neighbor_sequence_cannot_overwrite_decoded_telemetry(stored,fresh,accepted):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
        routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    n.data['now'].fill_(100)
    n.data['route_seq'].numpy()[0,0,1]=stored
    n.data['route_expiry'].numpy()[0,0,1]=1000
    n.data['hello_dv_seq'].numpy()[0,1,1]=fresh
    n.data['hello_rx_at_us'].numpy()[0,0,1]=50
    n.data['hello_active_at_us'].numpy()[0,1]=80
    n.data['hello_rx_pose'].numpy()[0,0,1,:]=.1
    n.data['hello_active_pose'].numpy()[0,1,:]=.9
    wp.launch(receive,dim=1,inputs=[n.state,n.dims],device='cpu')
    # RX cache records successful receive time, not the old active TX timestamp.
    assert int(n.data['hello_rx_at_us'].numpy()[0,0,1])==(100 if accepted else 50)
    assert float(n.data['hello_rx_pose'].numpy()[0,0,1,0])==pytest.approx(.9 if accepted else .1)
