"""Bounded array views for _start_v67; no full-struct reference ABI."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV418_start_v67_0:
        ack_power_setting_v392: wp.array2d(dtype=wp.float32)
        active_slot: wp.array2d(dtype=wp.int16)
        backoff_rem: wp.array2d(dtype=wp.int32)
        data_power_setting: wp.array2d(dtype=wp.float32)
        deadline: wp.array2d(dtype=wp.int32)
        direct_ack_end: wp.array2d(dtype=wp.int32)
        direct_ack_power_v392: wp.array2d(dtype=wp.float32)
        dsdv_ctrl_arrival: wp.array3d(dtype=wp.int32)
        dsdv_ctrl_head: wp.array2d(dtype=wp.uint8)
        dsdv_ctrl_ids: wp.array3d(dtype=wp.int32)
        dsdv_purge_due: wp.array2d(dtype=wp.int32)
        frame_tx_power: wp.array2d(dtype=wp.float32)
        frozen: wp.array2d(dtype=wp.uint8)
        gain: wp.array3d(dtype=wp.float32)
        hello_active_at_us: wp.array2d(dtype=wp.int32)
        hello_active_pose: wp.array3d(dtype=wp.float32)
        hello_active_xyz: wp.array3d(dtype=wp.float32)
        hello_offer_pose: wp.array3d(dtype=wp.float32)

    @wp.struct
    class NV418_start_v67_1:
        hello_pending: wp.array2d(dtype=wp.uint8)
        hello_power_setting: wp.array2d(dtype=wp.float32)
        next_hop: wp.array2d(dtype=wp.int8)
        now: wp.array(dtype=wp.int32)
        overflow: wp.array(dtype=wp.uint8)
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
        retries: wp.array2d(dtype=wp.uint8)
        route_expiry: wp.array3d(dtype=wp.int32)

    @wp.struct
    class NV418_start_v67_2:
        route_hop: wp.array3d(dtype=wp.int8)
        route_xyz: wp.array3d(dtype=wp.float32)
        rx_corrupt: wp.array2d(dtype=wp.uint8)
        rx_interf: wp.array2d(dtype=wp.float32)
        rx_interf_energy: wp.array2d(dtype=wp.float32)
        rx_interf_inst: wp.array2d(dtype=wp.float32)
        rx_interf_last_us: wp.array2d(dtype=wp.int32)
        rx_lock: wp.array2d(dtype=wp.int8)
        rx_lock_direct_ack: wp.array2d(dtype=wp.uint8)
        rx_lock_dur_us: wp.array2d(dtype=wp.int32)
        rx_rf_exposure_v383: wp.array2d(dtype=wp.float32)
        rx_sig: wp.array2d(dtype=wp.float32)
        rx_sig_energy: wp.array2d(dtype=wp.float32)
        source_attempt_count: wp.array4d(dtype=wp.uint8)
        source_attempt_expiry: wp.array4d(dtype=wp.int32)
        source_attempt_key: wp.array4d(dtype=wp.int32)
        source_listen_poll_due: wp.array2d(dtype=wp.int32)
        state: wp.array2d(dtype=wp.int8)

    @wp.struct
    class NV418_start_v67_3:
        stats_retransmit_started_v393: wp.array(dtype=wp.int32)
        tx_pkt_id: wp.array2d(dtype=wp.int32)
        tx_power_current: wp.array(dtype=wp.float32)
