"""v6.7 Warp Structs (`SimDimsV67`, `NetworkBuffersV67`) & UavNetSim PHY Constants."""
from __future__ import annotations

import math

try:
    import warp as wp
    # The discrete network/mission simulator is forward-only. Learner
    # gradients are computed in PyTorch, never through a Warp Tape.
    # Reference parameters require callers to omit unused Warp adjoints.
    wp.config.enable_backward = False
    HAS_WARP = True
except ImportError:
    wp = None
    HAS_WARP = False

# V311: borrowed radio defaults are generated directly from the pinned
# UavNetSim Python source, never duplicated as manually-maintained numbers.
# Python host resolves the constants; Warp JIT embeds these scalar values.
from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE as _US

UAVNETSIM_TX_POWER_W: float = _US["tx_power_w"]
UAVNETSIM_CCA_DBM: float = _US["cca_dbm"]
UAVNETSIM_CCA_W: float = _US["cca_w"]
UAVNETSIM_NOISE_W: float = _US["noise_w"]
UAVNETSIM_SNR_TH_LIN: float = _US["sinr_linear"]
SOURCE_CHANNEL_CHOICES: tuple[int,int,int] = tuple(_US["channel_choices_80211b"])
SOURCE_CHANNEL_OVERLAP_LIMIT: int = _US["channel_overlap_delta_limit"]
assert SOURCE_CHANNEL_CHOICES == (1,6,11) and SOURCE_CHANNEL_OVERLAP_LIMIT == 5
SOURCE_CH_0: int = SOURCE_CHANNEL_CHOICES[0]
SOURCE_CH_1: int = SOURCE_CHANNEL_CHOICES[1]
SOURCE_CH_2: int = SOURCE_CHANNEL_CHOICES[2]

PKT_DATA: int = 0
PKT_E2E_ACK: int = 1
PKT_HELLO: int = 2
FAULT_GENERATION: int = 3
PENDING_ACK_GRACE_V418: int = 2  # retained ACK custody after source DATA drop

ST_IDLE: int = 0
ST_DIFS: int = 1
ST_BACKOFF: int = 2
ST_TX: int = 3
ST_WAIT_ACK: int = 4
ST_SIFS: int = 5
ST_TX_ACK: int = 6

NEVER_US: int = 2_000_000_000
DIFS_US: int = _US["difs_us"]
SIFS_US: int = _US["sifs_us"]
SLOT_US: int = _US["slot_us"]
TX_MAC_ACK_US: int = _US["ack_airtime_us"]
ACK_TIMEOUT_US: int = _US["ack_timeout_us"]
CW_MIN: int = _US["cw_min"]
MAX_RETX: int = _US["max_retx"]
PKT_TTL_US: int = _US["packet_lifetime_us"]
PDR_BUCKET_US: int = 1_000_000  # V80 mission injection period
PDR_RING_V67: int = PKT_TTL_US // PDR_BUCKET_US + 1  # V251 legacy, unchanged
PDR_RING_V308: int = 128  # opt-in per-source monotone cohort index (power of 2)
PDR_RING_MASK_V308: int = PDR_RING_V308 - 1
HELLO_INT_US: int = _US["hello_interval_us"]
# Warp alone extends upstream's HELLO with the project-specific 20B pose telemetry.
from zhang_xue.communication.common import HELLO_TELEMETRY_BYTES, E2E_ACK_FRAME_BYTES
HELLO_V89_TX_US: int = _US["hello_airtime_us"] + HELLO_TELEMETRY_BYTES * _US["us_per_byte"]
NEIGHBOR82_TX_US: int = 82 * _US["us_per_byte"]  # 58B PHY/MAC/IP + 4B neighbor control + 20B pose
E2E_ACK_FRAME_US: int = E2E_ACK_FRAME_BYTES * _US["us_per_byte"]
UPSTREAM_HELLO_US: int = _US["hello_airtime_us"]
HELLO_JITTER_MIN_US: int = _US["hello_jitter_min_us"]
HELLO_JITTER_MAX_US: int = _US["hello_jitter_max_us"]
UPSTREAM_DATA_HEADER_US: int = _US["lower_header_us"]
ROUTE_TTL_US: int = _US["neighbor_lifetime_us"]
DSDV_PURGE_US: int = _US["dsdv_purge_interval_us"]
DSDV_WAITING_POLL_US: int = _US["dsdv_waiting_poll_us"]  # pinned Dsdv.__init__.check_interval
DSDV_FEED_POLL_US: int = _US["feed_packet_poll_us"]
V329_DELIVERED_WORDS: int = 512  # 16384 generated DATA ids per episode (6x1200 needs at most 7200), fail-closed beyond
DSDV_CTRL_CAP: int = 200  # V327: source DATA max queue-size envelope; source HELLO queue is unbounded, so fail closed above 200
SOURCE_PHY_ACK_CAP: int = 8  # V323 bounded independent source Channel.transmit ACK sidecars per node; fail closed on full
DSDV_SEEN_CAP: int = 1024  # exact open-addressed immediate HELLO ID set per radio; fail closed on full
SOURCE_ATTEMPT_CAP: int = 512  # bounded collision-resolving per packet/radio retry state; never replace live key

if HAS_WARP:
    wp.set_module_options({"enable_backward": False})

    @wp.struct
    class SimDimsV67:
        n_uav: wp.int32
        n_radio: wp.int32
        gcs_id: wp.int32
        grid_w: wp.int32
        num_cells: wp.int32
        q_cap: wp.int32
        p_cap: wp.int32
        k_entries: wp.int32
        max_hops: wp.int32
        scalable_wire: wp.int32
        enable_data_mule: wp.int32
        enable_peer: wp.int32
        enable_peer_telemetry: wp.int32
        decentralized_peer_select: wp.int32
        aoi_ewma: wp.int32
        aoi_eta: wp.float32
        upstream_hello_jitter: wp.int32
        # V312 explicit opt-in network-layer routing:
        # 0 legacy path-vector; 1 upstream Greedy; 2 upstream DSDV.
        route_mode: wp.int32
        neighbor82_v377: wp.int32  # 1: direct neighbor only; DSDV mode2 MAC, no DV advertise/relay
        mission_one_hop_guard_v396: wp.int32  # V365 task: no intermediate transit, independently of protocol
        dsdv_app_ack_priority_v388: wp.int32
        coalesce_queued_app_ack_v388: wp.int32
        enable_pdr_audit: wp.int32
        rx_lock_on_cca: wp.int32
        overlap_weighted_sinr_optin: wp.int32  # V307 optional partial-overlap model
        decouple_wait_ack: wp.int32  # V307 optional MAC wait/receive separation
        source_multichannel: wp.int32  # V323 original UavNetSim 1/6/11 packet channels
        hello_power_control: wp.int32  # V337 opt-in: per-radio per-frame HELLO power
        data_power_control: wp.int32  # V343 opt-in: per-node per-frame DATA only
        radio_listen_energy: wp.int32  # V345 opt-in: RX-decode/idle listening
        tx_power_w: wp.float32  # D5 world reference TX power for any masked reset
        gcs_hello_tx_power_w: wp.float32  # D5 GCS HELLO power before warmup
        ack_tx_power_w: wp.float32  # V373 fixed shared ACK PHY power (direct+E2E); default 0.1W
        ack_power_control_v392: wp.int32
        pa_slope: wp.float32  # DC Watts per RF Watt; original η_PA=.2 => 5.0  # V392 opt-in learned ACK power per physical transmitting radio
        node_mask_all: wp.uint32
        difs_us: wp.int32
        sifs_us: wp.int32
        slot_us: wp.int32
        cw_min: wp.int32
        cw_inclusive_upper: wp.int32
        enable_strongest_capture: wp.int32  # V165 opt-in PHY ablation; baseline 0
        max_retx: wp.int32
        ack_timeout_us: wp.int32
        data_header_us: wp.int32  # v300 legacy=280; upstream header profile=232

    @wp.struct
    class NetworkBuffersV67:
        now: wp.array(dtype=wp.int32)
        mission_epoch_us: wp.array(dtype=wp.int32)
        episode: wp.array(dtype=wp.int32)
        overflow: wp.array(dtype=wp.uint8)
        event_count: wp.array(dtype=wp.int32)
        next_pid: wp.array(dtype=wp.int32)
        next_seq: wp.array(dtype=wp.int32)
        tx_power_current: wp.array(dtype=wp.float32)
        hello_power_setting: wp.array2d(dtype=wp.float32)  # desired at next HELLO TX start, [E,R]
        data_power_setting: wp.array2d(dtype=wp.float32)  # desired at next DATA TX start [E,R]
        ack_power_setting_v392: wp.array2d(dtype=wp.float32)  # next MAC/E2E/PHY ACK RF setting of transmitter [E,R]
        direct_ack_power_v392: wp.array2d(dtype=wp.float32)  # immutable source-PHY ACK sidecar RF [E,R*8]
        ack_extra_energy_j_v392: wp.array2d(dtype=wp.float32)  # real ACK PA delta J vs base RF, all source frames
        frame_tx_power: wp.array2d(dtype=wp.float32)  # immutable main MAC frame Ptx, [E,R]
        hello_extra_energy_j: wp.array2d(dtype=wp.float32)  # extra DC joules vs base HELLO, current tick
        data_extra_energy_j: wp.array2d(dtype=wp.float32)  # frame-snap DATA PA DC delta current tick
        data_tx_airtime_us: wp.array2d(dtype=wp.int32)  # actual DATA only TX airtime in tick
        rx_decoded_airtime_us: wp.array2d(dtype=wp.int32)  # successfully decoded RX airtime per tick
        tx_union_airtime_us_v388: wp.array2d(dtype=wp.int32)
        radio_listen_energy_j: wp.array2d(dtype=wp.float32)  # RX/idle budget actually debited
        hello_tx_airtime_us: wp.array2d(dtype=wp.int32)  # actual HELLO TX airtime incl cross-window
        rng: wp.array2d(dtype=wp.uint64)
        hello_rng: wp.array2d(dtype=wp.uint64)
        radio_alive: wp.array2d(dtype=wp.uint8)
        radio_in_blackout_v396: wp.array2d(dtype=wp.uint8)  # independent of battery; Neighbor82 RF suspension only
        gain: wp.array3d(dtype=wp.float32)
        state: wp.array2d(dtype=wp.int8)
        deadline: wp.array2d(dtype=wp.int32)
        wait_ack_deadline: wp.array2d(dtype=wp.int32)
        wait_ack_pid: wp.array2d(dtype=wp.int32)
        wait_ack_nh: wp.array2d(dtype=wp.int8)
        hello_due: wp.array2d(dtype=wp.int32)
        hello_pending: wp.array2d(dtype=wp.uint8)
        dsdv_purge_due: wp.array2d(dtype=wp.int32)
        dsdv_ctrl_count: wp.array2d(dtype=wp.uint8)
        dsdv_ctrl_head: wp.array2d(dtype=wp.uint8)
        dsdv_ctrl_ids: wp.array3d(dtype=wp.int32)
        dsdv_ctrl_arrival: wp.array3d(dtype=wp.int32)
        tx_arrival_next: wp.array2d(dtype=wp.int32)
        dsdv_active_trigger_id: wp.array2d(dtype=wp.int32)
        dsdv_seen_ids: wp.array3d(dtype=wp.int32)
        dsdv_seen_ptr: wp.array2d(dtype=wp.uint8)
        dsdv_last_nh: wp.array3d(dtype=wp.int8)
        dsdv_trigger_generated: wp.array(dtype=wp.int32)
        dsdv_trigger_rx: wp.array(dtype=wp.int32)
        dsdv_trigger_rebroadcast: wp.array(dtype=wp.int32)
        dsdv_control_enqueued: wp.array(dtype=wp.int32)
        dsdv_control_lost: wp.array(dtype=wp.int32)
        v383_control_enqueued_total: wp.array(dtype=wp.int64)
        v383_control_lost_total: wp.array(dtype=wp.int64)
        v383_trigger_generated_total: wp.array(dtype=wp.int64)
        v383_trigger_rx_total: wp.array(dtype=wp.int64)
        v383_trigger_rebroadcast_total: wp.array(dtype=wp.int64)
        hello_dv_hop: wp.array3d(dtype=wp.int8)
        hello_dv_dist: wp.array3d(dtype=wp.int8)
        hello_dv_mask: wp.array3d(dtype=wp.uint32)
        route_seq: wp.array3d(dtype=wp.int32)
        hello_dv_seq: wp.array3d(dtype=wp.int32)
        # XYZ is independent of 4D packet telemetry (x,y,vx,vy).
        # Greedy source uses destination.coords at routing time.
        route_xyz: wp.array3d(dtype=wp.float32)
        hello_active_xyz: wp.array3d(dtype=wp.float32)
        hello_rx_xyz: wp.array4d(dtype=wp.float32)
        hello_offer_pose: wp.array3d(dtype=wp.float32)
        hello_active_pose: wp.array3d(dtype=wp.float32)
        hello_active_at_us: wp.array2d(dtype=wp.int32)
        hello_rx_pose: wp.array4d(dtype=wp.float32)
        hello_rx_at_us: wp.array3d(dtype=wp.int32)
        active_slot: wp.array2d(dtype=wp.int16)
        next_hop: wp.array2d(dtype=wp.int8)
        tx_pkt_id: wp.array2d(dtype=wp.int32)
        ack_dst: wp.array2d(dtype=wp.int8)
        ack_pid: wp.array2d(dtype=wp.int32)
        direct_ack_due: wp.array2d(dtype=wp.int32)
        direct_ack_end: wp.array2d(dtype=wp.int32)
        direct_ack_dst: wp.array2d(dtype=wp.int8)
        direct_ack_pid: wp.array2d(dtype=wp.int32)
        dsdv_feed_poll_phase: wp.array2d(dtype=wp.uint8)
        source_listen_poll_due: wp.array2d(dtype=wp.int32)
        source_attempt_key: wp.array4d(dtype=wp.int32)
        source_attempt_expiry: wp.array4d(dtype=wp.int32)
        source_attempt_count: wp.array4d(dtype=wp.uint8)
        rx_lock_direct_ack: wp.array2d(dtype=wp.uint8)
        source_direct_ack_last_sinr_db: wp.array2d(dtype=wp.float32)
        source_direct_ack_phy_ok: wp.array(dtype=wp.int32)
        source_direct_ack_phy_fail: wp.array(dtype=wp.int32)
        retries: wp.array2d(dtype=wp.uint8)
        backoff_rem: wp.array2d(dtype=wp.int32)
        frozen: wp.array2d(dtype=wp.uint8)
        rx_lock: wp.array2d(dtype=wp.int8)
        rx_corrupt: wp.array2d(dtype=wp.uint8)
        rx_interf: wp.array2d(dtype=wp.float32)
        rx_interf_last_us: wp.array2d(dtype=wp.int32)
        rx_lock_dur_us: wp.array2d(dtype=wp.int32)
        rx_interf_energy: wp.array2d(dtype=wp.float32)
        rx_rf_exposure_v383: wp.array2d(dtype=wp.float32)
        rx_interf_inst: wp.array2d(dtype=wp.float32)
        rx_sig_energy: wp.array2d(dtype=wp.float32)
        rx_sig: wp.array2d(dtype=wp.float32)
        tx_airtime: wp.array2d(dtype=wp.int32)
        q_order: wp.array3d(dtype=wp.uint8)
        q_used: wp.array3d(dtype=wp.uint8)
        q_count: wp.array2d(dtype=wp.uint8)
        q_type: wp.array3d(dtype=wp.uint8)
        q_pid: wp.array3d(dtype=wp.int32)
        q_src: wp.array3d(dtype=wp.int8)
        q_dst: wp.array3d(dtype=wp.int8)
        q_seq: wp.array3d(dtype=wp.int32)
        q_arrival: wp.array3d(dtype=wp.int32)
        q_expiry: wp.array3d(dtype=wp.int32)
        q_visited: wp.array3d(dtype=wp.uint32)
        q_hops: wp.array3d(dtype=wp.uint8)
        q_upstream_ttl: wp.array3d(dtype=wp.uint16)
        q_entries: wp.array3d(dtype=wp.uint8)
        q_word0: wp.array4d(dtype=wp.uint32)
        q_word1: wp.array4d(dtype=wp.uint32)
        route_hop: wp.array3d(dtype=wp.int8)
        route_dist: wp.array3d(dtype=wp.int8)
        route_mask: wp.array3d(dtype=wp.uint32)
        route_expiry: wp.array3d(dtype=wp.int32)
        received_pid: wp.array3d(dtype=wp.int32)
        received_ptr: wp.array2d(dtype=wp.uint8)
        delivered_seq: wp.array4d(dtype=wp.int32)
        dsdv_delivered_bitmap: wp.array4d(dtype=wp.uint32)
        delivered_ptr: wp.array3d(dtype=wp.uint8)
        delivered_ack_seq: wp.array4d(dtype=wp.int32)
        delivered_ack_ptr: wp.array3d(dtype=wp.uint8)
        ledger_pos: wp.array4d(dtype=wp.uint16)
        ledger_neg: wp.array4d(dtype=wp.uint16)
        ledger_gen: wp.array4d(dtype=wp.int16)
        ledger_rx_age_s: wp.array4d(dtype=wp.float32)
        ack_origin_gen: wp.array4d(dtype=wp.int16)
        dirty_dest: wp.array3d(dtype=wp.uint8)
        pending_seq: wp.array3d(dtype=wp.int32)
        pending_dst: wp.array3d(dtype=wp.int8)
        pending_valid: wp.array3d(dtype=wp.uint8)
        pending_expiry: wp.array3d(dtype=wp.int32)
        pending_entries: wp.array3d(dtype=wp.uint8)
        pending_word0: wp.array4d(dtype=wp.uint32)
        pending_word1: wp.array4d(dtype=wp.uint32)
        gcs_latest: wp.array2d(dtype=wp.int16)
        gcs_last_rx_us: wp.array2d(dtype=wp.int32)
        gcs_trigger_gen: wp.array2d(dtype=wp.int16)
        gcs_trigger_rx_us: wp.array2d(dtype=wp.int32)
        gcs_max_pos_hwm: wp.array2d(dtype=wp.uint16)
        gcs_max_neg_hwm: wp.array2d(dtype=wp.uint16)
        stats_gcs: wp.array(dtype=wp.int32)
        gcs_novel_evidence_v362: wp.array(dtype=wp.int32)  # newly accepted origin/cell DS entries, not packet count
        peer_novel_evidence_v364: wp.array(dtype=wp.int32)  # newly accepted DS entries at peers, not packet count
        gcs_max_gain_v364: wp.array(dtype=wp.int32)  # total positive/negative Zhang MAX count increases at GCS
        peer_max_gain_v364: wp.array(dtype=wp.int32)  # total positive/negative Zhang MAX count increases at peers
        stats_gcs_delivery_delay_us_v312: wp.array(dtype=wp.int64)
        stats_gcs_delivery_bits_v312: wp.array(dtype=wp.int64)
        stats_gcs_hops_v312: wp.array(dtype=wp.int64)
        stats_control_generated_v312: wp.array(dtype=wp.int32)
        # V313 cumulative counters per world, stable across done/reset.
        v313_completed_episodes: wp.array(dtype=wp.int32)
        v313_invalid_episodes: wp.array(dtype=wp.int32)
        v313_censored_unreceived_at_reset: wp.array(dtype=wp.int64)
        v313_gcs_offered_total: wp.array(dtype=wp.int64)
        v313_gcs_received_total: wp.array(dtype=wp.int64)
        v313_gcs_arrivals_total: wp.array(dtype=wp.int64)
        v313_gcs_delays_total_us: wp.array(dtype=wp.int64)
        v313_gcs_bits_total: wp.array(dtype=wp.int64)
        v313_gcs_hops_total: wp.array(dtype=wp.int64)
        v313_hello_generated_total: wp.array(dtype=wp.int64)
        source_bench_enabled: wp.array(dtype=wp.uint8)
        source_bench_generated: wp.array(dtype=wp.int32)
        source_bench_delivered: wp.array(dtype=wp.int32)
        pdr_gcs_requested: wp.array(dtype=wp.int32)
        pdr_gcs_admitted: wp.array(dtype=wp.int32)
        v329_gcs_requested_total: wp.array(dtype=wp.int64)
        v329_gcs_admitted_total: wp.array(dtype=wp.int64)
        pdr_gcs_offered: wp.array(dtype=wp.int32)
        pdr_gcs_received: wp.array(dtype=wp.int32)
        pdr_invalid: wp.array2d(dtype=wp.uint8)
        pdr_cohort_v308_enabled: wp.array(dtype=wp.int32) # constant per env, preserved at reset
        pdr_offer_idx: wp.array2d(dtype=wp.int32)
        pdr_seq_v308: wp.array3d(dtype=wp.int32)
        pdr_expiry_v308: wp.array3d(dtype=wp.int32)
        pdr_seq: wp.array3d(dtype=wp.int32)
        pdr_expiry: wp.array3d(dtype=wp.int32)
        stats_peer: wp.array(dtype=wp.int32)
        stats_mac_ack: wp.array(dtype=wp.int32)
        stats_e2e: wp.array(dtype=wp.int32)
        stats_retry: wp.array(dtype=wp.int32)
        stats_retransmit_started_v393: wp.array(dtype=wp.int32)
        stats_drop: wp.array(dtype=wp.int32)
        stats_ttl: wp.array(dtype=wp.int32)
        stats_loop: wp.array(dtype=wp.int32)
