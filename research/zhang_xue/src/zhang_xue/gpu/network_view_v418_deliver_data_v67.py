"""Narrow array descriptors for DATA delivery; no full-struct reference ABI."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV418_deliver_data_v67_0:
        active_slot: wp.array2d(dtype=wp.int16)
        delivered_ptr: wp.array3d(dtype=wp.uint8)
        delivered_seq: wp.array4d(dtype=wp.int32)
        dsdv_delivered_bitmap: wp.array4d(dtype=wp.uint32)
        frozen: wp.array2d(dtype=wp.uint8)
        gcs_last_rx_us: wp.array2d(dtype=wp.int32)
        gcs_latest: wp.array2d(dtype=wp.int16)
        gcs_max_gain_v364: wp.array(dtype=wp.int32)
        gcs_max_neg_hwm: wp.array2d(dtype=wp.uint16)
        gcs_max_pos_hwm: wp.array2d(dtype=wp.uint16)
        gcs_novel_evidence_v362: wp.array(dtype=wp.int32)
        gcs_trigger_gen: wp.array2d(dtype=wp.int16)
        gcs_trigger_rx_us: wp.array2d(dtype=wp.int32)
        hello_rng: wp.array2d(dtype=wp.uint64)
        ledger_gen: wp.array4d(dtype=wp.int16)
        ledger_neg: wp.array4d(dtype=wp.uint16)
        ledger_pos: wp.array4d(dtype=wp.uint16)
        ledger_rx_age_s: wp.array4d(dtype=wp.float32)

    @wp.struct
    class NV418_deliver_data_v67_1:
        mission_epoch_us: wp.array(dtype=wp.int32)
        next_pid: wp.array(dtype=wp.int32)
        now: wp.array(dtype=wp.int32)
        overflow: wp.array(dtype=wp.uint8)
        pdr_cohort_v308_enabled: wp.array(dtype=wp.int32)
        pdr_expiry: wp.array3d(dtype=wp.int32)
        pdr_expiry_v308: wp.array3d(dtype=wp.int32)
        pdr_gcs_received: wp.array(dtype=wp.int32)
        pdr_invalid: wp.array2d(dtype=wp.uint8)
        pdr_offer_idx: wp.array2d(dtype=wp.int32)
        pdr_seq: wp.array3d(dtype=wp.int32)
        pdr_seq_v308: wp.array3d(dtype=wp.int32)
        peer_max_gain_v364: wp.array(dtype=wp.int32)
        peer_novel_evidence_v364: wp.array(dtype=wp.int32)
        pending_dst: wp.array3d(dtype=wp.int8)
        pending_entries: wp.array3d(dtype=wp.uint8)
        pending_expiry: wp.array3d(dtype=wp.int32)
        pending_seq: wp.array3d(dtype=wp.int32)

    @wp.struct
    class NV418_deliver_data_v67_2:
        pending_valid: wp.array3d(dtype=wp.uint8)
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
        q_word0: wp.array4d(dtype=wp.uint32)
        q_word1: wp.array4d(dtype=wp.uint32)
        source_bench_delivered: wp.array(dtype=wp.int32)

    @wp.struct
    class NV418_deliver_data_v67_3:
        source_bench_enabled: wp.array(dtype=wp.uint8)
        state: wp.array2d(dtype=wp.int8)
        stats_drop: wp.array(dtype=wp.int32)
        stats_gcs: wp.array(dtype=wp.int32)
        stats_gcs_delivery_bits_v312: wp.array(dtype=wp.int64)
        stats_gcs_delivery_delay_us_v312: wp.array(dtype=wp.int64)
        stats_gcs_hops_v312: wp.array(dtype=wp.int64)
        stats_peer: wp.array(dtype=wp.int32)
        tx_arrival_next: wp.array2d(dtype=wp.int32)
