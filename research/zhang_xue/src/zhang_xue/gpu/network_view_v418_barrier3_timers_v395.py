"""Bounded array views for _barrier3_timers_v395; no full-struct reference ABI."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV418_barrier3_timers_v395_0:
        direct_ack_due: wp.array2d(dtype=wp.int32)
        direct_ack_end: wp.array2d(dtype=wp.int32)
        dsdv_control_enqueued: wp.array(dtype=wp.int32)
        dsdv_control_lost: wp.array(dtype=wp.int32)
        dsdv_ctrl_arrival: wp.array3d(dtype=wp.int32)
        dsdv_ctrl_count: wp.array2d(dtype=wp.uint8)
        dsdv_ctrl_head: wp.array2d(dtype=wp.uint8)
        dsdv_ctrl_ids: wp.array3d(dtype=wp.int32)
        dsdv_last_nh: wp.array3d(dtype=wp.int8)
        dsdv_purge_due: wp.array2d(dtype=wp.int32)
        dsdv_trigger_generated: wp.array(dtype=wp.int32)
        hello_due: wp.array2d(dtype=wp.int32)
        hello_pending: wp.array2d(dtype=wp.uint8)
        hello_rng: wp.array2d(dtype=wp.uint64)
        next_pid: wp.array(dtype=wp.int32)
        now: wp.array(dtype=wp.int32)
        overflow: wp.array(dtype=wp.uint8)
        pending_dst: wp.array3d(dtype=wp.int8)

    @wp.struct
    class NV418_barrier3_timers_v395_1:
        pending_entries: wp.array3d(dtype=wp.uint8)
        pending_expiry: wp.array3d(dtype=wp.int32)
        pending_seq: wp.array3d(dtype=wp.int32)
        pending_valid: wp.array3d(dtype=wp.uint8)
        q_arrival: wp.array3d(dtype=wp.int32)
        q_count: wp.array2d(dtype=wp.uint8)
        q_dst: wp.array3d(dtype=wp.int8)
        q_expiry: wp.array3d(dtype=wp.int32)
        q_order: wp.array3d(dtype=wp.uint8)
        q_seq: wp.array3d(dtype=wp.int32)
        q_src: wp.array3d(dtype=wp.int8)
        q_type: wp.array3d(dtype=wp.uint8)
        q_upstream_ttl: wp.array3d(dtype=wp.uint16)
        q_used: wp.array3d(dtype=wp.uint8)
        radio_alive: wp.array2d(dtype=wp.uint8)
        radio_in_blackout_v396: wp.array2d(dtype=wp.uint8)
        route_dist: wp.array3d(dtype=wp.int8)
        route_expiry: wp.array3d(dtype=wp.int32)

    @wp.struct
    class NV418_barrier3_timers_v395_2:
        route_hop: wp.array3d(dtype=wp.int8)
        route_mask: wp.array3d(dtype=wp.uint32)
        route_seq: wp.array3d(dtype=wp.int32)
        stats_control_generated_v312: wp.array(dtype=wp.int32)
        stats_ttl: wp.array(dtype=wp.int32)
        tx_arrival_next: wp.array2d(dtype=wp.int32)
