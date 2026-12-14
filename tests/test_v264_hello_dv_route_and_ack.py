"""V264: fail-closed HELLO route and end-to-end acknowledgement guards."""
from __future__ import annotations
from zhang_xue.gpu.network_view_v418_handle_hello_v67 import NV418_handle_hello_v67_0,NV418_handle_hello_v67_1

import pytest
import warp as wp

from zhang_xue.gpu.kernels.mac_v67 import _deliver_e2e_ack_v67, _handle_hello_v67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67


@wp.kernel
def _deliver_hello(s: NetworkBuffersV67, dims: SimDimsV67):
    _handle_hello_v67(NV418_handle_hello_v67_0(dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_last_nh=s.dsdv_last_nh,dsdv_seen_ids=s.dsdv_seen_ids,dsdv_trigger_rebroadcast=s.dsdv_trigger_rebroadcast,dsdv_trigger_rx=s.dsdv_trigger_rx,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_dv_dist=s.hello_dv_dist,hello_dv_hop=s.hello_dv_hop,hello_dv_mask=s.hello_dv_mask,hello_dv_seq=s.hello_dv_seq),NV418_handle_hello_v67_1(hello_pending=s.hello_pending,hello_rng=s.hello_rng,hello_rx_at_us=s.hello_rx_at_us,hello_rx_pose=s.hello_rx_pose,hello_rx_xyz=s.hello_rx_xyz,now=s.now,overflow=s.overflow,radio_alive=s.radio_alive,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz,stats_control_generated_v312=s.stats_control_generated_v312,tx_arrival_next=s.tx_arrival_next), dims, 0, 0, 1)


@wp.kernel
def _deliver_end_ack(s: NetworkBuffersV67, dims: SimDimsV67, origin: int):
    _deliver_e2e_ack_v67(s.ack_origin_gen,s.delivered_ack_ptr,s.delivered_ack_seq,s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.pending_word0,s.stats_e2e, dims, 0, 0, origin, 1001)


def _test_net(device):
    return WarpCompressedRadioNetworkV67(1, num_uavs=6, grid_w=2, device=device)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_current_next_hop_advertises_overlong_path_must_invalidate_old_route(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA not available")
    net = _test_net(device)
    s = net.data
    # Route receiver UAV0 -> next-hop UAV1 -> GCS6 (2 hops) is currently eligible.
    wp.to_torch(s["route_hop"])[0,0,6] = 1
    wp.to_torch(s["route_dist"])[0,0,6] = 2
    wp.to_torch(s["route_expiry"])[0,0,6] = 10_000_000
    # UAV1 now advertises a six-hop route; receiver would require seven > max_hops.
    wp.to_torch(s["hello_dv_hop"])[0,1,6] = 2
    wp.to_torch(s["hello_dv_dist"])[0,1,6] = 6
    wp.to_torch(s["hello_dv_mask"])[0,1,6] = (1 << 1) | (1 << 2)
    wp.launch(_deliver_hello, dim=1, inputs=[net.state, net.dims], device=device)
    assert int(s["route_hop"].numpy()[0,0,6]) == -1, "Invalid overlong HELLO must revoke the previous next-hop route"
    assert int(s["route_expiry"].numpy()[0,0,6]) == 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_e2e_ack_for_different_destination_must_not_release_pending_custody(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA not available")
    net = _test_net(device)
    s = net.data
    # UAV0 has an outstanding DATA custody for GCS6 with sequence 1001.
    wp.to_torch(s["pending_valid"])[0,0,0] = 1
    wp.to_torch(s["pending_seq"])[0,0,0] = 1001
    wp.to_torch(s["pending_dst"])[0,0,0] = 6
    wp.to_torch(s["pending_expiry"])[0,0,0] = int(s["now"].numpy()[0]) + 1_000_000
    wp.to_torch(s["pending_entries"])[0,0,0] = 1
    wp.to_torch(s["pending_word0"])[0,0,0,0] = ((12 << 17) | (2 << 5)) if net.dims.scalable_wire else ((12 << 12) | (2 << 3))
    # An ACK from unrelated UAV2 must not free GCS custody.
    wp.launch(_deliver_end_ack, dim=1, inputs=[net.state, net.dims, 2], device=device)
    assert int(s["pending_valid"].numpy()[0,0,0]) == 1
    assert int(s["ack_origin_gen"].numpy()[0,0,6,2]) == -1
    # The matching ACK from GCS6 must release it.
    wp.launch(_deliver_end_ack, dim=1, inputs=[net.state, net.dims, 6], device=device)
    assert int(s["pending_valid"].numpy()[0,0,0]) == 0
    assert int(s["ack_origin_gen"].numpy()[0,0,6,2]) == 12
