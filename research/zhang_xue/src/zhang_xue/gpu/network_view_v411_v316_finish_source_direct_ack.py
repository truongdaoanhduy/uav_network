"""Generated V411 narrowed zero-copy view descriptors for _v316_finish_source_direct_ack."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV411_v316_finish_source_direct_ack_0:
        ack_extra_energy_j_v392: wp.array2d(dtype=wp.float32)
        active_slot: wp.array2d(dtype=wp.int16)
        backoff_rem: wp.array2d(dtype=wp.int32)
        deadline: wp.array2d(dtype=wp.int32)
        direct_ack_dst: wp.array2d(dtype=wp.int8)
        direct_ack_end: wp.array2d(dtype=wp.int32)
        direct_ack_pid: wp.array2d(dtype=wp.int32)
        direct_ack_power_v392: wp.array2d(dtype=wp.float32)
        dsdv_purge_due: wp.array2d(dtype=wp.int32)
        frame_tx_power: wp.array2d(dtype=wp.float32)
        frozen: wp.array2d(dtype=wp.uint8)
        gain: wp.array3d(dtype=wp.float32)
        now: wp.array(dtype=wp.int32)
        q_count: wp.array2d(dtype=wp.uint8)
        q_order: wp.array3d(dtype=wp.uint8)

    @wp.struct
    class NV411_v316_finish_source_direct_ack_1:
        q_used: wp.array3d(dtype=wp.uint8)
        radio_alive: wp.array2d(dtype=wp.uint8)
        retries: wp.array2d(dtype=wp.uint8)
        rx_corrupt: wp.array2d(dtype=wp.uint8)
        rx_decoded_airtime_us: wp.array2d(dtype=wp.int32)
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

    @wp.struct
    class NV411_v316_finish_source_direct_ack_2:
        source_direct_ack_last_sinr_db: wp.array2d(dtype=wp.float32)
        source_direct_ack_phy_fail: wp.array(dtype=wp.int32)
        source_direct_ack_phy_ok: wp.array(dtype=wp.int32)
        state: wp.array2d(dtype=wp.int8)
        stats_mac_ack: wp.array(dtype=wp.int32)
        tx_airtime: wp.array2d(dtype=wp.int32)
        tx_pkt_id: wp.array2d(dtype=wp.int32)
        tx_power_current: wp.array(dtype=wp.float32)
        wait_ack_deadline: wp.array2d(dtype=wp.int32)
        wait_ack_nh: wp.array2d(dtype=wp.int8)
        wait_ack_pid: wp.array2d(dtype=wp.int32)
