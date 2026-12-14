"""Bounded array views for _handle_hello_v67; no full-struct reference ABI."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV418_handle_hello_v67_0:
        dsdv_active_trigger_id: wp.array2d(dtype=wp.int32)
        dsdv_control_enqueued: wp.array(dtype=wp.int32)
        dsdv_control_lost: wp.array(dtype=wp.int32)
        dsdv_ctrl_arrival: wp.array3d(dtype=wp.int32)
        dsdv_ctrl_count: wp.array2d(dtype=wp.uint8)
        dsdv_ctrl_head: wp.array2d(dtype=wp.uint8)
        dsdv_ctrl_ids: wp.array3d(dtype=wp.int32)
        dsdv_last_nh: wp.array3d(dtype=wp.int8)
        dsdv_seen_ids: wp.array3d(dtype=wp.int32)
        dsdv_trigger_rebroadcast: wp.array(dtype=wp.int32)
        dsdv_trigger_rx: wp.array(dtype=wp.int32)
        hello_active_at_us: wp.array2d(dtype=wp.int32)
        hello_active_pose: wp.array3d(dtype=wp.float32)
        hello_active_xyz: wp.array3d(dtype=wp.float32)
        hello_dv_dist: wp.array3d(dtype=wp.int8)
        hello_dv_hop: wp.array3d(dtype=wp.int8)
        hello_dv_mask: wp.array3d(dtype=wp.uint32)
        hello_dv_seq: wp.array3d(dtype=wp.int32)

    @wp.struct
    class NV418_handle_hello_v67_1:
        hello_pending: wp.array2d(dtype=wp.uint8)
        hello_rng: wp.array2d(dtype=wp.uint64)
        hello_rx_at_us: wp.array3d(dtype=wp.int32)
        hello_rx_pose: wp.array4d(dtype=wp.float32)
        hello_rx_xyz: wp.array4d(dtype=wp.float32)
        now: wp.array(dtype=wp.int32)
        overflow: wp.array(dtype=wp.uint8)
        radio_alive: wp.array2d(dtype=wp.uint8)
        route_dist: wp.array3d(dtype=wp.int8)
        route_expiry: wp.array3d(dtype=wp.int32)
        route_hop: wp.array3d(dtype=wp.int8)
        route_mask: wp.array3d(dtype=wp.uint32)
        route_seq: wp.array3d(dtype=wp.int32)
        route_xyz: wp.array3d(dtype=wp.float32)
        stats_control_generated_v312: wp.array(dtype=wp.int32)
        tx_arrival_next: wp.array2d(dtype=wp.int32)
