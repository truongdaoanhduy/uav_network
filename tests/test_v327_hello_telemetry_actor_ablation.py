"""V327 why +20B in HELLO: controlled DSDV decode, actor peer obs, no oracle.

The source DSDV routing table updates with either format. But without
the added 4x float32 (x, y, vx, vy) + int32 timestamp, the actor's
five neighbor slots have no decoded peer pose/velocity source.
"""
from zhang_xue.gpu.network_view_v418_handle_hello_v67 import NV418_handle_hello_v67_0,NV418_handle_hello_v67_1
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67,SimDimsV67,HELLO_V89_TX_US,UPSTREAM_HELLO_US,
)
from zhang_xue.gpu.kernels.mac_v67 import _handle_hello_v67
from zhang_xue.gpu.kernels.mission_v89_hello_peer import observe_hello_peers_v89
from zhang_xue.communication.common import HELLO_TELEMETRY_BYTES,US_PER_BYTE


@wp.kernel
def _controlled_decode_dsdv_hello(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    s.now[e]=600_000
    s.hello_active_at_us[e,1]=500_000
    s.hello_active_pose[e,1,0]=150.0
    s.hello_active_pose[e,1,1]=110.0
    s.hello_active_pose[e,1,2]=5.0
    s.hello_active_pose[e,1,3]=2.0
    s.hello_dv_seq[e,1,1]=4
    s.hello_dv_hop[e,1,1]=wp.int8(1)
    s.hello_dv_dist[e,1,1]=wp.int8(0)
    _handle_hello_v67(NV418_handle_hello_v67_0(dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_last_nh=s.dsdv_last_nh,dsdv_seen_ids=s.dsdv_seen_ids,dsdv_trigger_rebroadcast=s.dsdv_trigger_rebroadcast,dsdv_trigger_rx=s.dsdv_trigger_rx,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_dv_dist=s.hello_dv_dist,hello_dv_hop=s.hello_dv_hop,hello_dv_mask=s.hello_dv_mask,hello_dv_seq=s.hello_dv_seq),NV418_handle_hello_v67_1(hello_pending=s.hello_pending,hello_rng=s.hello_rng,hello_rx_at_us=s.hello_rx_at_us,hello_rx_pose=s.hello_rx_pose,hello_rx_xyz=s.hello_rx_xyz,now=s.now,overflow=s.overflow,radio_alive=s.radio_alive,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz,stats_control_generated_v312=s.stats_control_generated_v312,tx_arrival_next=s.tx_arrival_next),d,e,0,1)


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_hello_20b_is_for_actor_not_required_for_dsdv(device):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA deferred")
    assert HELLO_TELEMETRY_BYTES==20
    assert HELLO_V89_TX_US==UPSTREAM_HELLO_US+HELLO_TELEMETRY_BYTES*US_PER_BYTE
    assert (UPSTREAM_HELLO_US,HELLO_V89_TX_US)==(360,440)

    def run(enable):
        net=WarpCompressedRadioNetworkV67(
            1,num_uavs=6,grid_w=20,q_cap=8,k_entries=1,
            device=device,enable_peer_telemetry=enable,
            routing_profile="dsdv",source_multichannel=True,
        )
        wp.launch(_controlled_decode_dsdv_hello,dim=1,inputs=[net.state,net.dims],device=device)
        xyz=np.zeros((1,7,3),np.float32)
        xyz[0,0,:]=[100,100,50]
        v=np.zeros((1,6,2),np.float32)
        pos=wp.array(xyz,dtype=wp.float32,device=device)
        vel=wp.array(v,dtype=wp.float32,device=device)
        obs=wp.zeros((1,6,549),dtype=wp.float32,device=device)
        wp.launch(observe_hello_peers_v89,dim=(1,6),
                inputs=[net.state,pos,vel,obs,50.],device=device)
        return obs.numpy()[0,0,514:521],\
            int(net.data["hello_rx_at_us"].numpy()[0,0,1]),\
            int(net.data["route_hop"].numpy()[0,0,1])
    without,without_time,without_hop=run(False)
    with_tele,with_time,with_hop=run(True)
    assert without_hop==with_hop, "DSDV routing should not depend on peer pose"
    assert without_time==-1
    assert with_time==600_000  # D4-11: decoded cache anchored to RX completion
    assert without[4]==0 and without[5]==1 and without[6]==1
    np.testing.assert_allclose(with_tele[:4],[0.05,0.01,0.1,0.04],atol=1e-6)
    assert with_tele[4]==1
    assert with_tele[5]==pytest.approx(0.,abs=1e-6)  # freshly received at now
