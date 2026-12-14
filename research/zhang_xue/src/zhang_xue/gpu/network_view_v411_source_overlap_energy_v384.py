"""Generated V411 narrowed zero-copy view descriptors for _source_overlap_energy_v384."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.struct
    class NV411_source_overlap_energy_v384_0:
        active_slot: wp.array2d(dtype=wp.int16)
        direct_ack_dst: wp.array2d(dtype=wp.int8)
        direct_ack_end: wp.array2d(dtype=wp.int32)
        direct_ack_power_v392: wp.array2d(dtype=wp.float32)
        dsdv_ctrl_arrival: wp.array3d(dtype=wp.int32)
        dsdv_ctrl_head: wp.array2d(dtype=wp.uint8)
        dsdv_ctrl_ids: wp.array3d(dtype=wp.int32)
        dsdv_purge_due: wp.array2d(dtype=wp.int32)
        frame_tx_power: wp.array2d(dtype=wp.float32)
        gain: wp.array3d(dtype=wp.float32)
        hello_pending: wp.array2d(dtype=wp.uint8)
        next_hop: wp.array2d(dtype=wp.int8)
        now: wp.array(dtype=wp.int32)
        q_arrival: wp.array3d(dtype=wp.int32)
        q_count: wp.array2d(dtype=wp.uint8)

    @wp.struct
    class NV411_source_overlap_energy_v384_1:
        q_dst: wp.array3d(dtype=wp.int8)
        q_expiry: wp.array3d(dtype=wp.int32)
        q_order: wp.array3d(dtype=wp.uint8)
        q_type: wp.array3d(dtype=wp.uint8)
        q_used: wp.array3d(dtype=wp.uint8)
        radio_alive: wp.array2d(dtype=wp.uint8)
        radio_in_blackout_v396: wp.array2d(dtype=wp.uint8)
        retries: wp.array2d(dtype=wp.uint8)
        route_expiry: wp.array3d(dtype=wp.int32)
        route_hop: wp.array3d(dtype=wp.int8)
        rx_decoded_airtime_us: wp.array2d(dtype=wp.int32)
        rx_interf_energy: wp.array2d(dtype=wp.float32)
        rx_interf_last_us: wp.array2d(dtype=wp.int32)
        rx_rf_exposure_v383: wp.array2d(dtype=wp.float32)
        state: wp.array2d(dtype=wp.int8)

    @wp.struct
    class NV411_source_overlap_energy_v384_2:
        tx_union_airtime_us_v388: wp.array2d(dtype=wp.int32)
        overflow: wp.array(dtype=wp.uint8)
