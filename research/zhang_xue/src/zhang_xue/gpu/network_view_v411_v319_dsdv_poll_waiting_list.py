"""Generated V411 narrowed zero-copy view descriptors for _v319_dsdv_poll_waiting_list."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV411_v319_dsdv_poll_waiting_list_0:
        now: wp.array(dtype=wp.int32)
        pending_dst: wp.array3d(dtype=wp.int8)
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

    @wp.struct
    class NV411_v319_dsdv_poll_waiting_list_1:
        q_used: wp.array3d(dtype=wp.uint8)
        route_expiry: wp.array3d(dtype=wp.int32)
        route_hop: wp.array3d(dtype=wp.int8)
        stats_ttl: wp.array(dtype=wp.int32)
        tx_arrival_next: wp.array2d(dtype=wp.int32)
