"""Generated V411 narrowed zero-copy view descriptors for _qpush_v67."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV411_qpush_v67_0:
        active_slot: wp.array2d(dtype=wp.int16)
        frozen: wp.array2d(dtype=wp.uint8)
        hello_rng: wp.array2d(dtype=wp.uint64)
        now: wp.array(dtype=wp.int32)
        pdr_cohort_v308_enabled: wp.array(dtype=wp.int32)
        pdr_expiry: wp.array3d(dtype=wp.int32)
        pdr_expiry_v308: wp.array3d(dtype=wp.int32)
        pdr_offer_idx: wp.array2d(dtype=wp.int32)
        pdr_seq: wp.array3d(dtype=wp.int32)
        pdr_seq_v308: wp.array3d(dtype=wp.int32)
        pending_dst: wp.array3d(dtype=wp.int8)
        pending_entries: wp.array3d(dtype=wp.uint8)
        pending_expiry: wp.array3d(dtype=wp.int32)
        pending_seq: wp.array3d(dtype=wp.int32)
        pending_valid: wp.array3d(dtype=wp.uint8)

    @wp.struct
    class NV411_qpush_v67_1:
        q_arrival: wp.array3d(dtype=wp.int32)
        q_count: wp.array2d(dtype=wp.uint8)
        q_dst: wp.array3d(dtype=wp.int8)
        q_entries: wp.array3d(dtype=wp.uint8)
        q_expiry: wp.array3d(dtype=wp.int32)
        q_hops: wp.array3d(dtype=wp.uint8)
        q_order: wp.array3d(dtype=wp.uint8)
        q_pid: wp.array3d(dtype=wp.int32)
        q_seq: wp.array3d(dtype=wp.int32)
        q_src: wp.array3d(dtype=wp.int8)
        q_type: wp.array3d(dtype=wp.uint8)
        q_upstream_ttl: wp.array3d(dtype=wp.uint16)
        q_used: wp.array3d(dtype=wp.uint8)
        q_visited: wp.array3d(dtype=wp.uint32)
        state: wp.array2d(dtype=wp.int8)

    @wp.struct
    class NV411_qpush_v67_2:
        stats_drop: wp.array(dtype=wp.int32)
        tx_arrival_next: wp.array2d(dtype=wp.int32)
