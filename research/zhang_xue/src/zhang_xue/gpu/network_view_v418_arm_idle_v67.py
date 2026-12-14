"""Bounded array views for _arm_idle_v67; no full-struct reference ABI."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV418_arm_idle_v67_0:
        active_slot: wp.array2d(dtype=wp.int16)
        backoff_rem: wp.array2d(dtype=wp.int32)
        deadline: wp.array2d(dtype=wp.int32)
        direct_ack_end: wp.array2d(dtype=wp.int32)
        direct_ack_power_v392: wp.array2d(dtype=wp.float32)
        dsdv_ctrl_arrival: wp.array3d(dtype=wp.int32)
        dsdv_ctrl_head: wp.array2d(dtype=wp.uint8)
        dsdv_ctrl_ids: wp.array3d(dtype=wp.int32)
        dsdv_feed_poll_phase: wp.array2d(dtype=wp.uint8)
        dsdv_purge_due: wp.array2d(dtype=wp.int32)
        frame_tx_power: wp.array2d(dtype=wp.float32)
        frozen: wp.array2d(dtype=wp.uint8)
        gain: wp.array3d(dtype=wp.float32)
        hello_pending: wp.array2d(dtype=wp.uint8)
        now: wp.array(dtype=wp.int32)
        overflow: wp.array(dtype=wp.uint8)
        pending_dst: wp.array3d(dtype=wp.int8)
        pending_entries: wp.array3d(dtype=wp.uint8)

    @wp.struct
    class NV418_arm_idle_v67_1:
        pending_expiry: wp.array3d(dtype=wp.int32)
        pending_seq: wp.array3d(dtype=wp.int32)
        pending_valid: wp.array3d(dtype=wp.uint8)
        q_arrival: wp.array3d(dtype=wp.int32)
        q_count: wp.array2d(dtype=wp.uint8)
        q_dst: wp.array3d(dtype=wp.int8)
        q_expiry: wp.array3d(dtype=wp.int32)
        q_order: wp.array3d(dtype=wp.uint8)
        q_pid: wp.array3d(dtype=wp.int32)
        q_seq: wp.array3d(dtype=wp.int32)
        q_src: wp.array3d(dtype=wp.int8)
        q_type: wp.array3d(dtype=wp.uint8)
        q_upstream_ttl: wp.array3d(dtype=wp.uint16)
        q_used: wp.array3d(dtype=wp.uint8)
        radio_alive: wp.array2d(dtype=wp.uint8)
        radio_in_blackout_v396: wp.array2d(dtype=wp.uint8)
        retries: wp.array2d(dtype=wp.uint8)
        route_expiry: wp.array3d(dtype=wp.int32)

    @wp.struct
    class NV418_arm_idle_v67_2:
        route_hop: wp.array3d(dtype=wp.int8)
        source_attempt_count: wp.array4d(dtype=wp.uint8)
        source_attempt_expiry: wp.array4d(dtype=wp.int32)
        source_attempt_key: wp.array4d(dtype=wp.int32)
        source_listen_poll_due: wp.array2d(dtype=wp.int32)
        state: wp.array2d(dtype=wp.int8)
        stats_drop: wp.array(dtype=wp.int32)
        stats_ttl: wp.array(dtype=wp.int32)
        wait_ack_deadline: wp.array2d(dtype=wp.int32)
