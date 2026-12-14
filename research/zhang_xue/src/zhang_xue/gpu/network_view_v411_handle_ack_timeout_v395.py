"""Generated V411 narrowed zero-copy view descriptors for _handle_ack_timeout_v395."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV411_handle_ack_timeout_v395_0:
        active_slot: wp.array2d(dtype=wp.int16)
        backoff_rem: wp.array2d(dtype=wp.int32)
        deadline: wp.array2d(dtype=wp.int32)
        frozen: wp.array2d(dtype=wp.uint8)
        next_hop: wp.array2d(dtype=wp.int8)
        now: wp.array(dtype=wp.int32)
        overflow: wp.array(dtype=wp.uint8)
        pending_dst: wp.array3d(dtype=wp.int8)
        pending_entries: wp.array3d(dtype=wp.uint8)
        pending_expiry: wp.array3d(dtype=wp.int32)
        pending_seq: wp.array3d(dtype=wp.int32)
        pending_valid: wp.array3d(dtype=wp.uint8)
        q_count: wp.array2d(dtype=wp.uint8)
        q_dst: wp.array3d(dtype=wp.int8)
        q_order: wp.array3d(dtype=wp.uint8)

    @wp.struct
    class NV411_handle_ack_timeout_v395_1:
        q_seq: wp.array3d(dtype=wp.int32)
        q_src: wp.array3d(dtype=wp.int8)
        q_type: wp.array3d(dtype=wp.uint8)
        q_upstream_ttl: wp.array3d(dtype=wp.uint16)
        q_used: wp.array3d(dtype=wp.uint8)
        retries: wp.array2d(dtype=wp.uint8)
        route_dist: wp.array3d(dtype=wp.int8)
        route_expiry: wp.array3d(dtype=wp.int32)
        route_hop: wp.array3d(dtype=wp.int8)
        route_mask: wp.array3d(dtype=wp.uint32)
        source_attempt_count: wp.array4d(dtype=wp.uint8)
        source_attempt_expiry: wp.array4d(dtype=wp.int32)
        source_attempt_key: wp.array4d(dtype=wp.int32)
        state: wp.array2d(dtype=wp.int8)
        stats_drop: wp.array(dtype=wp.int32)

    @wp.struct
    class NV411_handle_ack_timeout_v395_2:
        stats_retry: wp.array(dtype=wp.int32)
        wait_ack_deadline: wp.array2d(dtype=wp.int32)
        wait_ack_nh: wp.array2d(dtype=wp.int8)
        wait_ack_pid: wp.array2d(dtype=wp.int32)
