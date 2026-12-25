"""v6.7 Parameterized Parallel Reset Kernels for `NetworkBuffersV67`."""
from __future__ import annotations

import numpy as np

from zhang_xue.gpu.state_v67 import (
    HAS_WARP,
    NEVER_US,
    UAVNETSIM_TX_POWER_W,
    DSDV_PURGE_US, DSDV_WAITING_POLL_US, DSDV_CTRL_CAP, DSDV_SEEN_CAP, SOURCE_ATTEMPT_CAP, SOURCE_PHY_ACK_CAP, V329_DELIVERED_WORDS,
    PDR_RING_V67,
    PDR_RING_V308,
    ST_IDLE,
    NetworkBuffersV67,
    SimDimsV67,
    wp,
)

if HAS_WARP:
    from ..gcs_packet_liveness_v414 import count_live_gcs_v414
    from zhang_xue.gpu.kernels.mac_rng_v251 import mac_draw_v251, mac_reset_key_v251, mac_next_state_v251

    @wp.kernel
    def reset_world_v67(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        done: wp.array(dtype=wp.uint8),
        seed: int,
        record_completed: int,
    ):
        e = wp.tid()
        if done[e] == wp.uint8(0):
            return
        # V313: fold the completed episode's network metrics BEFORE counters
        # are wiped. Initial world reset has now==0 and must NOT count.
        # Only source-derived DSDV canonical routing is aggregated.
        if record_completed != 0 and dims.route_mode == 2 and s.now[e] > s.mission_epoch_us[e]:
            s.v313_completed_episodes[e] = s.v313_completed_episodes[e] + 1
            s.v383_control_enqueued_total[e] += wp.int64(s.dsdv_control_enqueued[e])
            s.v383_control_lost_total[e] += wp.int64(s.dsdv_control_lost[e])
            s.v383_trigger_generated_total[e] += wp.int64(s.dsdv_trigger_generated[e])
            s.v383_trigger_rx_total[e] += wp.int64(s.dsdv_trigger_rx[e])
            s.v383_trigger_rebroadcast_total[e] += wp.int64(s.dsdv_trigger_rebroadcast[e])
            s.v329_gcs_requested_total[e] += wp.int64(s.pdr_gcs_requested[e])
            s.v329_gcs_admitted_total[e] += wp.int64(s.pdr_gcs_admitted[e])
            s.v313_gcs_offered_total[e] += wp.int64(s.pdr_gcs_offered[e])
            s.v313_gcs_received_total[e] += wp.int64(s.pdr_gcs_received[e])
            s.v313_gcs_arrivals_total[e] += wp.int64(s.stats_gcs[e])
            s.v313_gcs_delays_total_us[e] += s.stats_gcs_delivery_delay_us_v312[e]
            s.v313_gcs_bits_total[e] += s.stats_gcs_delivery_bits_v312[e]
            s.v313_gcs_hops_total[e] += s.stats_gcs_hops_v312[e]
            s.v313_hello_generated_total[e] += wp.int64(s.stats_control_generated_v312[e])
            if dims.neighbor82_v377!=0:
                s.v313_censored_unreceived_at_reset[e]+=wp.int64(count_live_gcs_v414(
                    s.q_used,s.q_type,s.q_src,s.q_dst,s.q_seq,s.q_expiry,s.radio_alive,
                    s.pdr_seq_v308,s.now,s.state,s.active_slot,s.deadline,e,dims.n_uav,dims.gcs_id))
            invalid = int(0)
            for u in range(dims.n_uav):
                if s.pdr_invalid[e, u] != wp.uint8(0):
                    invalid = 1
                for k in range(PDR_RING_V308):
                    # Positive seq means unique offered DATA not yet received.
                    # A reset censors unreceived in-flight packets permanently.
                    seq = s.pdr_seq_v308[e, u, k]
                    if dims.neighbor82_v377==0 and seq > 0 and s.pdr_expiry_v308[e, u, k] > s.now[e]:
                        s.v313_censored_unreceived_at_reset[e] += wp.int64(1)
            if invalid != 0:
                s.v313_invalid_episodes[e] += 1
        s.now[e] = 0
        s.mission_epoch_us[e] = 0
        s.episode[e] = s.episode[e] + 1
        s.overflow[e] = wp.uint8(0)
        s.event_count[e] = 0
        s.source_direct_ack_phy_ok[e] = 0
        s.source_direct_ack_phy_fail[e] = 0
        for i in range(dims.n_radio + (1+SOURCE_PHY_ACK_CAP)*dims.n_radio*dims.n_radio):
            s.rx_interf_energy[e,i] = 0.0
            s.rx_rf_exposure_v383[e,i] = 0.0
        s.next_pid[e] = 1
        s.next_seq[e] = 1
        base_tx = dims.tx_power_w if dims.tx_power_w > 0.0 else UAVNETSIM_TX_POWER_W
        ack_tx = dims.ack_tx_power_w if dims.ack_tx_power_w > 0.0 else base_tx
        gcs_hello_tx = dims.gcs_hello_tx_power_w if dims.gcs_hello_tx_power_w > 0.0 else base_tx
        s.tx_power_current[e] = base_tx
        s.stats_gcs[e] = 0
        s.gcs_novel_evidence_v362[e] = 0
        s.stats_gcs_delivery_delay_us_v312[e] = wp.int64(0)
        s.stats_gcs_delivery_bits_v312[e] = wp.int64(0)
        s.stats_gcs_hops_v312[e] = wp.int64(0)
        s.stats_control_generated_v312[e] = 0
        s.dsdv_trigger_generated[e] = 0
        s.dsdv_trigger_rx[e] = 0
        s.dsdv_trigger_rebroadcast[e] = 0
        s.dsdv_control_enqueued[e] = 0
        s.dsdv_control_lost[e] = 0
        s.source_bench_enabled[e] = wp.uint8(0)
        s.source_bench_generated[e] = 0
        s.source_bench_delivered[e] = 0
        s.pdr_gcs_requested[e] = 0
        s.pdr_gcs_admitted[e] = 0
        s.pdr_gcs_offered[e] = 0
        s.pdr_gcs_received[e] = 0
        for u in range(dims.n_uav):
            s.pdr_invalid[e, u] = wp.uint8(0)
            s.pdr_offer_idx[e, u] = 0
            for slot in range(PDR_RING_V308):
                s.pdr_seq_v308[e, u, slot] = 0
                s.pdr_expiry_v308[e, u, slot] = 0
            for bucket in range(PDR_RING_V67):
                s.pdr_seq[e, u, bucket] = 0
                s.pdr_expiry[e, u, bucket] = 0
        s.stats_peer[e] = 0
        s.peer_novel_evidence_v364[e] = 0
        s.gcs_max_gain_v364[e] = 0
        s.peer_max_gain_v364[e] = 0
        s.stats_mac_ack[e] = 0
        s.stats_e2e[e] = 0
        s.stats_retry[e] = 0
        s.stats_retransmit_started_v393[e] = 0
        s.stats_drop[e] = 0
        s.stats_ttl[e] = 0
        s.stats_loop[e] = 0
        for r in range(dims.n_radio):
            s.source_direct_ack_last_sinr_db[e,r] = 0.0
            rng = mac_reset_key_v251(seed, e, r, s.episode[e])
            # The legacy initial HELLO jitter consumes one RNG draw.
            # Preserve byte-identical mode-2/Neighbor82 MAC streams.
            s.rng[e,r] = rng if dims.route_mode == 2 else mac_next_state_v251(rng)
            s.hello_rng[e, r] = mac_reset_key_v251(seed ^ 0x48334C4F, e, r, s.episode[e])
            # Independent channel stream. Distribution matches source choice(1,6,11);
            # Python MT19937 bit-for-bit equivalence is NOT claimed.
            s.hello_rng[e, r+dims.n_radio] = mac_reset_key_v251(seed ^ 0x4348414E, e, r, s.episode[e])
            s.dsdv_purge_due[e,r + 2*dims.n_radio] = wp.int32(1)
            s.dsdv_purge_due[e,r + 3*dims.n_radio] = wp.int32(1)
            s.dsdv_purge_due[e,r + 4*dims.n_radio] = wp.int32(1)
            s.radio_alive[e, r] = wp.uint8(1)
            s.radio_in_blackout_v396[e, r] = wp.uint8(0)
            s.state[e, r] = wp.int8(ST_IDLE)
            s.deadline[e, r] = NEVER_US
            s.wait_ack_deadline[e, r] = NEVER_US
            s.wait_ack_pid[e, r] = -1
            s.wait_ack_nh[e, r] = wp.int8(-1)
            # Pinned UavNetSim DSDV starts its periodic HELLO coroutine
            # immediately at SimPy t=0; MAC contention then provides jitter.
            # The prior Warp 0..19999us startup offset was not in UavNetSim.
            s.hello_due[e, r] = (
                0 if dims.route_mode == 2
                else int(mac_draw_v251(rng) % wp.uint32(20000))
            )
            s.hello_pending[e, r] = wp.uint8(0)
            s.dsdv_purge_due[e, r] = (DSDV_PURGE_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0
                                     else NEVER_US)  # V379: no unused DSDV purge events in Neighbor82
            s.dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0 else NEVER_US
            s.dsdv_ctrl_head[e, r] = wp.uint8(0)
            s.dsdv_ctrl_count[e, r] = wp.uint8(0)
            s.tx_arrival_next[e, r] = 1
            s.dsdv_active_trigger_id[e, r] = 0
            s.dsdv_seen_ptr[e, r] = wp.uint8(0)
            for k in range(DSDV_CTRL_CAP):
                s.dsdv_ctrl_arrival[e, r, k] = 0
                s.dsdv_ctrl_ids[e, r, k] = 0
                s.dsdv_ctrl_ids[e,r,k + DSDV_CTRL_CAP] = wp.int32(1)
                s.dsdv_ctrl_ids[e,r,k + 2*DSDV_CTRL_CAP] = wp.int32(-1)
            for k in range(DSDV_SEEN_CAP):
                s.dsdv_seen_ids[e, r, k] = 0
            s.hello_active_at_us[e, r] = -1
            for k in range(3):
                s.route_xyz[e, r, k] = 0.0
                s.hello_active_xyz[e, r, k] = 0.0
            for k in range(4):
                s.hello_offer_pose[e, r, k] = 0.0
                s.hello_active_pose[e, r, k] = 0.0
            s.active_slot[e, r] = wp.int16(-1)
            s.next_hop[e, r] = wp.int8(-1)
            s.tx_pkt_id[e, r] = -1
            s.ack_dst[e, r] = wp.int8(-1)
            s.ack_pid[e, r] = -1
            for ack_k in range(SOURCE_PHY_ACK_CAP):
                ack_ix = r + ack_k*dims.n_radio
                s.direct_ack_due[e, ack_ix] = NEVER_US
                s.direct_ack_end[e, ack_ix] = NEVER_US
                s.direct_ack_power_v392[e, ack_ix] = ack_tx
                s.direct_ack_dst[e, ack_ix] = wp.int8(-1)
                s.direct_ack_pid[e, ack_ix] = -1
                if ack_k > 0:
                    s.dsdv_purge_due[e,r + (4+ack_k)*dims.n_radio] = 1
            s.dsdv_feed_poll_phase[e, r] = wp.uint8(0)
            s.source_listen_poll_due[e, r] = NEVER_US
            s.source_listen_poll_due[e, r + dims.n_radio] = NEVER_US
            for origin in range(dims.n_radio):
                for bucket in range(SOURCE_ATTEMPT_CAP):
                    s.source_attempt_key[e,r,origin,bucket] = 0
                    s.source_attempt_expiry[e,r,origin,bucket] = 0
                    s.source_attempt_count[e,r,origin,bucket] = wp.uint8(0)
            s.rx_lock_direct_ack[e, r] = wp.uint8(0)
            s.retries[e, r] = wp.uint8(0)
            s.backoff_rem[e, r] = 0
            s.backoff_rem[e,r+dims.n_radio]=0
            s.frozen[e, r] = wp.uint8(0)
            s.rx_lock[e, r] = wp.int8(-1)
            s.rx_corrupt[e, r] = wp.uint8(0)
            s.rx_interf[e, r] = 0.0
            s.rx_interf_last_us[e, r] = 0
            s.rx_lock_dur_us[e, r] = 0
            s.rx_interf_energy[e, r] = 0.0
            s.rx_interf_inst[e, r] = 0.0
            s.rx_sig_energy[e, r] = 0.0
            s.rx_sig[e, r] = 0.0
            s.tx_airtime[e, r] = 0
            s.hello_power_setting[e, r] = gcs_hello_tx if r == dims.gcs_id else base_tx
            s.data_power_setting[e, r] = base_tx
            s.ack_power_setting_v392[e,r] = base_tx if (dims.ack_power_control_v392 != 0 and r == dims.gcs_id) else ack_tx
            s.ack_extra_energy_j_v392[e,r] = 0.0
            s.data_extra_energy_j[e, r] = 0.0
            s.data_tx_airtime_us[e, r] = 0
            s.rx_decoded_airtime_us[e, r] = 0
            s.tx_union_airtime_us_v388[e,r] = 0
            s.radio_listen_energy_j[e, r] = 0.0
            s.frame_tx_power[e, r] = base_tx
            s.hello_extra_energy_j[e, r] = 0.0
            s.hello_tx_airtime_us[e,r] = 0
            s.q_count[e, r] = wp.uint8(0)
            s.received_ptr[e, r] = wp.uint8(0)
            for k in range(16):
                s.received_pid[e, r, k] = -1
            for q in range(dims.q_cap):
                s.q_pid[e,r,q] = -1
                s.q_src[e,r,q] = wp.int8(-1)
                s.q_dst[e,r,q] = wp.int8(-1)
                s.q_seq[e,r,q] = -1
                s.q_type[e,r,q] = wp.uint8(0)
                s.q_visited[e,r,q] = wp.uint32(0)
                s.q_hops[e,r,q] = wp.uint8(0)
                s.q_upstream_ttl[e,r,q] = wp.uint16(0)
                s.q_entries[e,r,q] = wp.uint8(0)
                for k_ent in range(dims.k_entries):
                    s.q_word0[e,r,q,k_ent] = wp.uint32(0)
                    s.q_word1[e,r,q,k_ent] = wp.uint32(0)
                s.q_expiry[e, r, q] = 0  # inactive FIFO head must not inherit old episode
                s.q_order[e, r, q] = wp.uint8(0)
                s.q_used[e, r, q] = wp.uint8(0)
                s.q_arrival[e, r, q] = 0
                s.q_expiry[e,r,q + 2*dims.q_cap] = wp.int32(1)
                s.q_expiry[e,r,q + dims.q_cap] = 0
                s.q_expiry[e,r,q + 3*dims.q_cap] = 0  # immutable-birth extension counter
            for d in range(dims.n_radio):
                s.gain[e, r, d] = 0.0
                s.route_hop[e, r, d] = wp.int8(-1)
                s.route_dist[e, r, d] = wp.int8(127)
                s.route_mask[e, r, d] = wp.uint32(0)
                s.route_expiry[e, r, d] = 0
                s.dsdv_last_nh[e, r, d] = wp.int8(-1)
                s.hello_dv_hop[e, r, d] = wp.int8(-1)
                s.hello_dv_dist[e, r, d] = wp.int8(127)
                s.hello_dv_mask[e, r, d] = wp.uint32(0)
                # UavNetSim DSDV initializes node self-seq = identifier*2.
                s.route_seq[e, r, d] = r * 2 if dims.route_mode == 2 and r == d else -1
                s.hello_dv_seq[e, r, d] = -1
                if dims.route_mode == 2 and r == d:
                    s.route_hop[e, r, d] = wp.int8(r)
                    s.route_dist[e, r, d] = wp.int8(0)
                    s.route_expiry[e, r, d] = NEVER_US
                    s.dsdv_last_nh[e, r, d] = wp.int8(r)
                for k in range(3):
                    s.hello_rx_xyz[e, r, d, k] = 0.0
                s.hello_rx_at_us[e, r, d] = -1
                for k in range(4):
                    s.hello_rx_pose[e, r, d, k] = 0.0
                for word in range(V329_DELIVERED_WORDS):
                    s.dsdv_delivered_bitmap[e, r, d, word] = wp.uint32(0)
                s.delivered_ptr[e, r, d] = wp.uint8(0)
                s.delivered_ack_ptr[e, r, d] = wp.uint8(0)
                for k in range(16):
                    s.delivered_seq[e, r, d, k] = -1
                    s.delivered_ack_seq[e, r, d, k] = -1
            if r < dims.n_uav:
                for d in range(dims.n_radio):
                    s.dirty_dest[e, r, d] = wp.uint8(0)
                for p in range(dims.p_cap):
                    s.pending_valid[e, r, p] = wp.uint8(0)
                    s.pending_dst[e, r, p] = wp.int8(-1)
                    s.pending_seq[e, r, p] = -1
                    s.pending_expiry[e, r, p] = 0
                    s.pending_entries[e, r, p] = wp.uint8(0)
                    for k_ent in range(dims.k_entries):
                        s.pending_word0[e,r,p,k_ent] = wp.uint32(0)
                        s.pending_word1[e,r,p,k_ent] = wp.uint32(0)

    @wp.kernel
    def reset_cells_v67(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        done: wp.array(dtype=wp.uint8),
    ):
        e, cid = wp.tid()
        if done[e] == wp.uint8(0) or cid >= dims.num_cells:
            return
        s.gcs_latest[e, cid] = wp.int16(-1)
        s.gcs_last_rx_us[e, cid] = -1
        s.gcs_trigger_gen[e,cid] = wp.int16(-1)
        s.gcs_trigger_rx_us[e,cid] = -1
        s.gcs_max_pos_hwm[e,cid] = wp.uint16(0)
        s.gcs_max_neg_hwm[e,cid] = wp.uint16(0)
        for r in range(dims.n_radio):
            for o in range(dims.n_uav):
                s.ledger_pos[e, r, o, cid] = wp.uint16(0)
                s.ledger_neg[e, r, o, cid] = wp.uint16(0)
                s.ledger_gen[e, r, o, cid] = wp.int16(-1)
                s.ledger_rx_age_s[e, r, o, cid] = wp.float32(0.0)
        for u in range(dims.n_uav):
            for d in range(dims.n_radio):
                for o in range(dims.n_uav):
                    s.ack_origin_gen[e, u, d, o * dims.num_cells + cid] = wp.int16(-1)


def reset_all_v67(
    state: NetworkBuffersV67,
    dims: SimDimsV67,
    done: np.ndarray,
    num_envs: int,
    seed: int,
    device: str,
) -> None:
    d_gpu = wp.array(np.asarray(done, dtype=np.uint8), dtype=wp.uint8, device=device)
    wp.launch(reset_world_v67, dim=num_envs, inputs=[state, dims, d_gpu, int(seed), 1], device=device)
    wp.launch(
        reset_cells_v67,
        dim=(num_envs, int(dims.num_cells)),
        inputs=[state, dims, d_gpu],
        device=device,
    )
