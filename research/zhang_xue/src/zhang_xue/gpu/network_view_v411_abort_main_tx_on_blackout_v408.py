"""Generated V411 narrowed zero-copy view descriptors for abort_main_tx_on_blackout_v408."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV411_abort_main_tx_on_blackout_v408_0:
        ack_dst: wp.array2d(dtype=wp.int8)
        ack_pid: wp.array2d(dtype=wp.int32)
        active_slot: wp.array2d(dtype=wp.int16)
        backoff_rem: wp.array2d(dtype=wp.int32)
        deadline: wp.array2d(dtype=wp.int32)
        frozen: wp.array2d(dtype=wp.uint8)
        next_hop: wp.array2d(dtype=wp.int8)
        now: wp.array(dtype=wp.int32)
        q_seq: wp.array3d(dtype=wp.int32)
        q_src: wp.array3d(dtype=wp.int8)
        q_type: wp.array3d(dtype=wp.uint8)
        q_upstream_ttl: wp.array3d(dtype=wp.uint16)
        q_used: wp.array3d(dtype=wp.uint8)
        retries: wp.array2d(dtype=wp.uint8)
        source_attempt_count: wp.array4d(dtype=wp.uint8)

    @wp.struct
    class NV411_abort_main_tx_on_blackout_v408_1:
        source_attempt_expiry: wp.array4d(dtype=wp.int32)
        source_attempt_key: wp.array4d(dtype=wp.int32)
        state: wp.array2d(dtype=wp.int8)
        tx_pkt_id: wp.array2d(dtype=wp.int32)
