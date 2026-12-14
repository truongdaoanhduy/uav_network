"""Generated V411 narrowed zero-copy view descriptors for _v315_purge_dsdv."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV411_v315_purge_dsdv_0:
        dsdv_control_enqueued: wp.array(dtype=wp.int32)
        dsdv_control_lost: wp.array(dtype=wp.int32)
        dsdv_ctrl_arrival: wp.array3d(dtype=wp.int32)
        dsdv_ctrl_count: wp.array2d(dtype=wp.uint8)
        dsdv_ctrl_head: wp.array2d(dtype=wp.uint8)
        dsdv_ctrl_ids: wp.array3d(dtype=wp.int32)
        dsdv_last_nh: wp.array3d(dtype=wp.int8)
        dsdv_trigger_generated: wp.array(dtype=wp.int32)
        hello_pending: wp.array2d(dtype=wp.uint8)
        hello_rng: wp.array2d(dtype=wp.uint64)
        next_pid: wp.array(dtype=wp.int32)
        overflow: wp.array(dtype=wp.uint8)
        route_dist: wp.array3d(dtype=wp.int8)
        route_expiry: wp.array3d(dtype=wp.int32)
        route_hop: wp.array3d(dtype=wp.int8)

    @wp.struct
    class NV411_v315_purge_dsdv_1:
        route_mask: wp.array3d(dtype=wp.uint32)
        route_seq: wp.array3d(dtype=wp.int32)
        stats_control_generated_v312: wp.array(dtype=wp.int32)
        tx_arrival_next: wp.array2d(dtype=wp.int32)
