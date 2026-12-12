"""V327 why +20B in HELLO: controlled DSDV decode, actor peer obs, no oracle.

The source DSDV routing table updates with either format. But without
the added 4x float32 (x, y, vx, vy) + int32 timestamp, the actor's
five neighbor slots have no decoded peer pose/velocity source.
"""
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
    _handle_hello_v67(s,d,e,0,1)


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
