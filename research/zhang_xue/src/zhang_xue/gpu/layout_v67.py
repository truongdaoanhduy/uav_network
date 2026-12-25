"""v6.7 Parameterized Compressed Warp SoA Schema with 4D `ack_origin_gen` (`int16`).

Replaces the 3D `ack_pos/ack_neg/ack_gen` (100,800 B/env) with a single packed 4D
`ack_origin_gen` (`int16`, shape `(num_uavs, radio_n, num_uavs * num_cells)` = 201,600 B/env),
which represents freshness only when each source/cell has a strictly increasing
generation timestamp. Same-timestamp count changes cannot be represented. The
ACK watermark alone saves 604,800 B/env versus naive 4D `(pos, neg, ts)` at 6/20x20;
this does not prove event, raw-count or whole-simulator equivalence.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

from .state_v67 import PDR_RING_V67, PDR_RING_V308, DSDV_SEEN_CAP, DSDV_CTRL_CAP, SOURCE_PHY_ACK_CAP, V329_DELIVERED_WORDS

LAYOUT_ID_V251 = "v67_datamule_splitmix64_pdr_v251"

Q_V67: int = 32
Q_V67_MAX: int = 200  # V309: upstream max 200, active_slot int16; q_count/order uint8
K_V67: int = 62
DEDUP_RING_V67: int = 16
ENV_SCALAR_FIELDS_V67 = frozenset((
    "now", "mission_epoch_us", "episode", "overflow", "event_count", "next_pid", "next_seq",
    "tx_power_current", "pdr_cohort_v308_enabled",
    "stats_gcs", "gcs_novel_evidence_v362", "gcs_max_gain_v364", "stats_peer", "peer_novel_evidence_v364", "peer_max_gain_v364", "stats_mac_ack", "stats_e2e", "stats_retry", "stats_retransmit_started_v393", "stats_drop",
    "stats_gcs_delivery_delay_us_v312", "stats_gcs_delivery_bits_v312",
    "stats_gcs_hops_v312", "stats_control_generated_v312",
    "dsdv_trigger_generated", "dsdv_trigger_rx", "dsdv_trigger_rebroadcast",
    "source_direct_ack_phy_ok", "source_direct_ack_phy_fail",
    "dsdv_control_enqueued", "dsdv_control_lost",
    "v383_control_enqueued_total", "v383_control_lost_total", "v383_trigger_generated_total", "v383_trigger_rx_total", "v383_trigger_rebroadcast_total",
    "v313_completed_episodes", "v313_invalid_episodes",
    "v313_censored_unreceived_at_reset",
    "v313_gcs_offered_total", "v313_gcs_received_total", "v313_gcs_arrivals_total",
    "v313_gcs_delays_total_us", "v313_gcs_bits_total",
    "v313_gcs_hops_total", "v313_hello_generated_total",
    "stats_ttl", "stats_loop", "source_bench_enabled", "source_bench_generated", "source_bench_delivered", "pdr_gcs_requested", "pdr_gcs_admitted", "v329_gcs_requested_total", "v329_gcs_admitted_total", "pdr_gcs_offered", "pdr_gcs_received",
))


def make_shapes_v67(
    num_uavs: int = 6,
    grid_w: int = 20,
    q_cap: int = Q_V67,
    k_entries: int = K_V67,
    pending_window: int = 1,
) -> dict:
    """Parameterized compressed SoA shapes for any (num_uavs <= 30, grid_w^2 <= 4096)."""
    if type(k_entries) is not int or not (1 <= k_entries <= K_V67):
        raise ValueError(f"k_entries must be int in [1, {K_V67}]")
    if type(pending_window) is not int or pending_window not in (1, 2, 4):
        raise ValueError("pending_window must be one of 1, 2, 4")
    u_n = int(num_uavs)
    r_n = u_n + 1
    cells = int(grid_w) * int(grid_w)
    p_cap = max(1, u_n) * pending_window
    return {
        "now": ((1,), np.int32),
        "mission_epoch_us": ((1,), np.int32),
        "episode": ((1,), np.int32),
        "overflow": ((1,), np.uint8),
        "event_count": ((1,), np.int32),
        "next_pid": ((1,), np.int32),
        "next_seq": ((1,), np.int32),
        "tx_power_current": ((1,), np.float32),
        "hello_power_setting": ((r_n,), np.float32),
        "data_power_setting": ((r_n,), np.float32),
        "ack_power_setting_v392": ((r_n,), np.float32),
        "ack_extra_energy_j_v392": ((r_n,), np.float32),
        "data_extra_energy_j": ((r_n,), np.float32),
        "data_tx_airtime_us": ((r_n,), np.int32),
        "rx_decoded_airtime_us": ((r_n,), np.int32),
        "tx_union_airtime_us_v388": ((r_n,), np.int32),
        "radio_listen_energy_j": ((r_n,), np.float32),
        "frame_tx_power": ((r_n,), np.float32),
        "hello_extra_energy_j": ((r_n,), np.float32),
        "hello_tx_airtime_us": ((r_n,), np.int32),
        "rng": ((r_n,), np.uint64),
        "hello_rng": ((2*r_n,), np.uint64),  # [0:R] HELLO RNG, [R:2R] source channel RNG
        "radio_alive": ((r_n,), np.uint8),
        "radio_in_blackout_v396": ((r_n,), np.uint8),
        "gain": ((r_n, r_n), np.float32),
        "state": ((r_n,), np.int8),
        "deadline": ((r_n,), np.int32),
        "wait_ack_deadline": ((r_n,), np.int32),
        "wait_ack_pid": ((r_n,), np.int32),
        "wait_ack_nh": ((r_n,), np.int8),
        "hello_due": ((r_n,), np.int32),
        "hello_pending": ((r_n,), np.uint8),
        # [0:R] original purge every 500ms; [R:2R] independent waiting_list 600ms.
        "dsdv_purge_due": (((4+SOURCE_PHY_ACK_CAP)*r_n,), np.int32),  # 0:R purge; R:2R waiting; 2R:3R TX; 3R:4R PHY ACK slot0; 4R:5R MAC ACK; slots1-7 at (4+slot)*R
        "dsdv_ctrl_count": ((r_n,), np.uint8),
        "dsdv_ctrl_head": ((r_n,), np.uint8),
        "dsdv_ctrl_ids": ((r_n, 3*DSDV_CTRL_CAP), np.int32),  # token, channel, Neighbor82 packet sequence
        "dsdv_ctrl_arrival": ((r_n, DSDV_CTRL_CAP), np.int32),  # source-queue admission tickets
        "tx_arrival_next": ((r_n,), np.int32),
        "dsdv_active_trigger_id": ((r_n,), np.int32),
        "dsdv_seen_ids": ((r_n, DSDV_SEEN_CAP), np.int32),
        "dsdv_seen_ptr": ((r_n,), np.uint8),
        "dsdv_last_nh": ((r_n, r_n), np.int8),
        "dsdv_trigger_generated": ((1,), np.int32),
        "dsdv_trigger_rx": ((1,), np.int32),
        "dsdv_trigger_rebroadcast": ((1,), np.int32),
        "dsdv_control_enqueued": ((1,), np.int32),
        "dsdv_control_lost": ((1,), np.int32),
        "hello_dv_hop": ((r_n, r_n), np.int8),
        "hello_dv_dist": ((r_n, r_n), np.int8),
        "hello_dv_mask": ((r_n, r_n), np.uint32),
        "route_seq": ((r_n, r_n), np.int32),
        "hello_dv_seq": ((r_n, r_n), np.int32),
        "route_xyz": ((r_n, 3), np.float32),
        "hello_active_xyz": ((r_n, 3), np.float32),
        "hello_rx_xyz": ((r_n, r_n, 3), np.float32),
        "hello_offer_pose": ((r_n, 4), np.float32),
        "hello_active_pose": ((r_n, 4), np.float32),
        "hello_active_at_us": ((r_n,), np.int32),
        "hello_rx_pose": ((r_n, r_n, 4), np.float32),
        "hello_rx_at_us": ((r_n, r_n), np.int32),
        "active_slot": ((r_n,), np.int16),
        "next_hop": ((r_n,), np.int8),
        "tx_pkt_id": ((r_n,), np.int32),
        "ack_dst": ((r_n,), np.int8),
        "ack_pid": ((r_n,), np.int32),
        # V316: pinned UavNetSim network-layer ACK goes via direct Phy.unicast
        # without the data MAC channel_states request. Independent sidecar.
        "direct_ack_due": ((SOURCE_PHY_ACK_CAP*r_n,), np.int32),
        "direct_ack_end": ((SOURCE_PHY_ACK_CAP*r_n,), np.int32),
        "direct_ack_power_v392": ((SOURCE_PHY_ACK_CAP*r_n,), np.float32),
        "direct_ack_dst": ((SOURCE_PHY_ACK_CAP*r_n,), np.int8),
        "direct_ack_pid": ((SOURCE_PHY_ACK_CAP*r_n,), np.int32),
        "dsdv_feed_poll_phase": ((r_n,), np.uint8),
        # Keep independent 1us listen and 20us busy-slot timers in ONE array
        # to avoid inflating the giant Warp NetworkBuffersV67 struct ABI.
        # [0:R] => listen, [R:2R] => busy.
        "source_listen_poll_due": ((2 * r_n,), np.int32),
        # Open-addressed exact live sequence keys; source uses a Python per-packet dictionary.
        # Original DataPacket.number_retransmission_attempt[radio] is shared
        # across shallow-copied relayed duplicates. 32 active source packet
        # sequences per 10s TTL; collision on live key fails closed.
        "source_attempt_key": ((r_n, r_n, 512), np.int32),
        "source_attempt_expiry": ((r_n, r_n, 512), np.int32),
        "source_attempt_count": ((r_n, r_n, 512), np.uint8),
        "rx_lock_direct_ack": ((r_n,), np.uint8),
        "source_direct_ack_last_sinr_db": ((r_n,), np.float32),
        "source_direct_ack_phy_ok": ((1,), np.int32),
        "source_direct_ack_phy_fail": ((1,), np.int32),
        "retries": ((r_n,), np.uint8),
        "backoff_rem": ((2 * r_n,), np.int32),
        "frozen": ((r_n,), np.uint8),
        "rx_lock": ((r_n,), np.int8),
        "rx_corrupt": ((r_n,), np.uint8),
        "rx_interf": ((r_n,), np.float32),
        "rx_interf_last_us": ((r_n,), np.int32),
        "rx_lock_dur_us": ((r_n,), np.int32),
        # Keep legacy one-R receiver-lock layout intact, append per-frame
        # main/PHY-sidecar overlap energies (2 * R * R) for source DSDV.
        # No new wp.array descriptor: CUDA Warp kernel stack stays bounded.
        "rx_interf_energy": ((r_n + (1+SOURCE_PHY_ACK_CAP) * r_n * r_n,), np.float32),
        "rx_rf_exposure_v383": ((r_n + (1+SOURCE_PHY_ACK_CAP) * r_n * r_n,), np.float32),
        "rx_interf_inst": ((r_n,), np.float32),
        "rx_sig_energy": ((r_n,), np.float32),
        "rx_sig": ((r_n,), np.float32),
        "tx_airtime": ((r_n,), np.int32),
        "q_order": ((r_n, q_cap), np.uint8),
        "q_used": ((r_n, q_cap), np.uint8),
        "q_count": ((r_n,), np.uint8),
        "q_type": ((r_n, q_cap), np.uint8),
        "q_pid": ((r_n, q_cap), np.int32),
        "q_src": ((r_n, q_cap), np.int8),
        "q_dst": ((r_n, q_cap), np.int8),
        "q_seq": ((r_n, q_cap), np.int32),
        "q_arrival": ((r_n, q_cap), np.int32),
        # [0:Q] immutable packet expiration; [Q:2Q] source DSDV waiting check
        # due (0=normal TX queue; nonzero=waiting_list).
        "q_expiry": ((r_n, 4*q_cap), np.int32),  # [0:Q] effective TTL; [Q:2Q] waiting tag; [2Q:3Q] channel; [3Q:4Q] blackout extension
        "q_visited": ((r_n, q_cap), np.uint32),
        "q_hops": ((r_n, q_cap), np.uint8),
        "q_upstream_ttl": ((r_n, q_cap), np.uint16),
        "q_entries": ((r_n, q_cap), np.uint8),
        "q_word0": ((r_n, q_cap, k_entries), np.uint32),
        "q_word1": ((r_n, q_cap, k_entries), np.uint32),
        "route_hop": ((r_n, r_n), np.int8),
        "route_dist": ((r_n, r_n), np.int8),
        "route_mask": ((r_n, r_n), np.uint32),
        "route_expiry": ((r_n, r_n), np.int32),
        # Hop-local admission dedup is separate from application delivery dedup.
        "received_pid": ((r_n, DEDUP_RING_V67), np.int32),
        "received_ptr": ((r_n,), np.uint8),
        "delivered_seq": ((r_n, r_n, DEDUP_RING_V67), np.int32),
        "dsdv_delivered_bitmap": ((r_n, r_n, V329_DELIVERED_WORDS), np.uint32),
        "delivered_ptr": ((r_n, r_n), np.uint8),
        "delivered_ack_seq": ((r_n, r_n, DEDUP_RING_V67), np.int32),
        "delivered_ack_ptr": ((r_n, r_n), np.uint8),
        "ledger_pos": ((r_n, u_n, cells), np.uint16),
        "ledger_neg": ((r_n, u_n, cells), np.uint16),
        "ledger_gen": ((r_n, u_n, cells), np.int16),
        "ledger_rx_age_s": ((r_n, u_n, cells), np.float32),
        # Packed 4D multi-origin E2E ACK watermark: (src, dst, origin * cells + cid)
        "ack_origin_gen": ((u_n, r_n, u_n * cells), np.int16),
        "dirty_dest": ((u_n, r_n), np.uint8),
        "pending_seq": ((u_n, p_cap), np.int32),
        "pending_dst": ((u_n, p_cap), np.int8),
        "pending_valid": ((u_n, p_cap), np.uint8),
        "pending_expiry": ((u_n, p_cap), np.int32),
        "pending_entries": ((u_n, p_cap), np.uint8),
        "pending_word0": ((u_n, p_cap, k_entries), np.uint32),
        "pending_word1": ((u_n, p_cap, k_entries), np.uint32),
        "gcs_latest": ((cells,), np.int16),
        "gcs_last_rx_us": ((cells,), np.int32),
        "gcs_trigger_gen": ((cells,), np.int16),
        "gcs_trigger_rx_us": ((cells,), np.int32),
        "gcs_max_pos_hwm": ((cells,), np.uint16),
        "gcs_max_neg_hwm": ((cells,), np.uint16),
        "stats_gcs": ((1,), np.int32),
        "stats_gcs_delivery_delay_us_v312": ((1,), np.int64),
        "stats_gcs_delivery_bits_v312": ((1,), np.int64),
        "stats_gcs_hops_v312": ((1,), np.int64),
        "stats_control_generated_v312": ((1,), np.int32),
        # These survive selective episode resets. Never reset by reset_world_v67.
        "v383_control_enqueued_total": ((1,), np.int64),
        "v383_control_lost_total": ((1,), np.int64),
        "v383_trigger_generated_total": ((1,), np.int64),
        "v383_trigger_rx_total": ((1,), np.int64),
        "v383_trigger_rebroadcast_total": ((1,), np.int64),
        "v313_completed_episodes": ((1,), np.int32),
        "v313_invalid_episodes": ((1,), np.int32),
        "v313_censored_unreceived_at_reset": ((1,), np.int64),
        "v313_gcs_offered_total": ((1,), np.int64),
        "v313_gcs_received_total": ((1,), np.int64),
        "v313_gcs_arrivals_total": ((1,), np.int64),
        "v313_gcs_delays_total_us": ((1,), np.int64),
        "v313_gcs_bits_total": ((1,), np.int64),
        "v313_gcs_hops_total": ((1,), np.int64),
        "v313_hello_generated_total": ((1,), np.int64),
        # V330 source-only traffic benchmark, separate from RL GCS PDR.
        "source_bench_enabled": ((1,), np.uint8),
        "source_bench_generated": ((1,), np.int32),
        "source_bench_delivered": ((1,), np.int32),
        "pdr_gcs_requested": ((1,), np.int32),
        "pdr_gcs_admitted": ((1,), np.int32),
        "v329_gcs_requested_total": ((1,), np.int64),
        "v329_gcs_admitted_total": ((1,), np.int64),
        "pdr_gcs_offered": ((1,), np.int32),
        "pdr_gcs_received": ((1,), np.int32),
        "pdr_invalid": ((u_n,), np.uint8),
        "pdr_cohort_v308_enabled": ((1,), np.int32),
        "pdr_offer_idx": ((u_n,), np.int32),
        "pdr_seq_v308": ((u_n, PDR_RING_V308), np.int32),
        "pdr_expiry_v308": ((u_n, PDR_RING_V308), np.int32),
        "pdr_seq": ((u_n, PDR_RING_V67), np.int32),
        "pdr_expiry": ((u_n, PDR_RING_V67), np.int32),
        "gcs_novel_evidence_v362": ((1,), np.int32),
        "stats_peer": ((1,), np.int32),
        "peer_novel_evidence_v364": ((1,), np.int32),
        "gcs_max_gain_v364": ((1,), np.int32),
        "peer_max_gain_v364": ((1,), np.int32),
        "stats_mac_ack": ((1,), np.int32),
        "stats_e2e": ((1,), np.int32),
        "stats_retry": ((1,), np.int32),
        "stats_retransmit_started_v393": ((1,), np.int32),
        "stats_drop": ((1,), np.int32),
        "stats_ttl": ((1,), np.int32),
        "stats_loop": ((1,), np.int32),
    }


def backing_bytes_per_environment_v67(
    num_uavs: int = 6, grid_w: int = 20, q_cap: int = Q_V67,
    k_entries: int = K_V67, pending_window: int = 1,
) -> int:
    if isinstance(q_cap, bool) or not isinstance(q_cap, int) or not (1 <= q_cap <= Q_V67_MAX):
        raise ValueError(f"q_cap must be an integer in [1, {Q_V67_MAX}]")
    shapes = make_shapes_v67(num_uavs=num_uavs, grid_w=grid_w, q_cap=q_cap, k_entries=k_entries, pending_window=pending_window)
    return sum(math.prod(sh) * np.dtype(dtype).itemsize for sh, dtype in shapes.values())


def assert_network_allocation_fits(
    num_envs: int, num_uavs: int, grid_w: int, *, free_bytes: int,
    q_cap: int = Q_V67, k_entries: int = K_V67, pending_window: int = 1, reserve_bytes: int = 3 * 1024**3, safety_fraction: float = 0.85,
) -> dict:
    """Preflight *network SoA* against measured free VRAM, including headroom.

    Does NOT estimate model activations, temporary buffers, training replay or
    CUDA compilation overhead. Passing is necessary, never sufficient.
    """
    if not (isinstance(num_envs, int) and num_envs > 0
            and isinstance(free_bytes, int) and free_bytes >= 0
            and isinstance(reserve_bytes, int) and reserve_bytes >= 0
            and 0.0 < safety_fraction <= 1.0):
        raise ValueError("invalid memory preflight arguments")
    estimated = backing_bytes_per_environment_v67(num_uavs, grid_w, q_cap=q_cap, k_entries=k_entries, pending_window=pending_window) * num_envs
    available = max(0, int(free_bytes * safety_fraction) - reserve_bytes)
    if estimated > available:
        raise MemoryError(
            f"Network SoA {estimated} B exceeds safe {available} B; "
            f"reduce num_envs/num_uavs/grid_w or use another GPU"
        )
    return {'estimated_network_bytes': estimated,
            'safe_allocation_limit_bytes': available,
            'raw_free_bytes': free_bytes,
            'note': 'Necessary network-only check, not full training fit'}


def v67_gpu_memory_budget(
    num_envs_per_gpu: int = 2048,
    num_uavs: int = 6,
    grid_w: int = 20,
    replay_capacity: int = 300_000,
    obs_dim: int = 514,
    q_cap: int = Q_V67,
    k_entries: int = K_V67, pending_window: int = 1,
) -> Dict[str, float]:
    """Network/replay T4 budget; W2/W4 opt-in affects pending-buffer bytes."""
    from zhang_xue.learners.state_derived_replay import estimate_replay_bytes

    soa_bytes = backing_bytes_per_environment_v67(
        num_uavs=num_uavs, grid_w=grid_w, q_cap=q_cap,
        k_entries=k_entries, pending_window=pending_window,
    )
    network_gib = (soa_bytes * num_envs_per_gpu) / (1024 ** 3)
    replay_gib = estimate_replay_bytes(
        replay_capacity, num_uavs, obs_dim, 2, 3, store_state=False
    ) / (1024 ** 3)
    pytorch_cuda_reserve_gib = 3.0
    total_gib = network_gib + replay_gib + pytorch_cuda_reserve_gib
    return {
        "layout_id": LAYOUT_ID_V251,
        "num_envs_per_gpu": float(num_envs_per_gpu),
        "num_uavs": float(num_uavs),
        "grid_w": float(grid_w),
        "soa_bytes_per_env": float(soa_bytes),
        "network_soa_gib": round(network_gib, 3),
        "replay_buffer_gib": round(replay_gib, 3),
        "pytorch_cuda_reserve_gib": pytorch_cuda_reserve_gib,
        "estimated_total_gib": round(total_gib, 3),
        "t4_vram_gib": 16.0,
        "fits_single_t4_16gib": float(total_gib < 14.5),
    }
