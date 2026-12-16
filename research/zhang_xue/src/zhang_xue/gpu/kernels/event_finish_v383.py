"""v6.7/v7.1 Parameterized Warp CSMA/CA Discrete-Event Step Kernel."""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.network_view_v418_finish_tx_v67 import NV418_finish_tx_v67_0,NV418_finish_tx_v67_1,NV418_finish_tx_v67_2,NV418_finish_tx_v67_3,NV418_finish_tx_v67_4,NV418_finish_tx_v67_5,NV418_finish_tx_v67_6,NV418_finish_tx_v67_7
    from zhang_xue.gpu.network_view_v418_handle_hello_v67 import NV418_handle_hello_v67_0,NV418_handle_hello_v67_1
    from zhang_xue.gpu.network_view_v418_deliver_data_v67 import NV418_deliver_data_v67_0,NV418_deliver_data_v67_1,NV418_deliver_data_v67_2,NV418_deliver_data_v67_3
    from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
    from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383

    from zhang_xue.gpu.kernels.mac_rng_v251 import mac_draw_v251, mac_next_state_v251
    from zhang_xue.gpu.kernels.mac_v67 import (
        _busy_v67,
        _deliver_data_v67,
        _deliver_e2e_ack_v67,
        _handle_hello_v67,
        _promote_pos_v67,
        _qpop_pos_v67,
        _qpush_v67,
        _rand_slot_v67,
        _source_attempt_bucket_v318,
        _start_v67,
        _sum_interf_v67,
        _source_overlap_energy_v319,
        _source_frame_sinr_v319,
        _flush_rx_interf_v307,
        _refresh_interf_v307,
        _v337_main_tx_w,
    )
    from zhang_xue.gpu.state_v67 import (
        HAS_WARP,
        HELLO_INT_US,
        HELLO_V89_TX_US,
        NEIGHBOR82_TX_US,
        E2E_ACK_FRAME_US,
        UPSTREAM_HELLO_US,
        HELLO_JITTER_MIN_US,
        HELLO_JITTER_MAX_US,
        DSDV_PURGE_US,
        DSDV_CTRL_CAP,
        SOURCE_PHY_ACK_CAP,
        DSDV_FEED_POLL_US,
        DSDV_WAITING_POLL_US,
        NEVER_US,
        PKT_DATA,
        PKT_E2E_ACK,
        PKT_HELLO,
        ST_BACKOFF,
        ST_DIFS,
        ST_IDLE,
        ST_SIFS,
        ST_TX,
        ST_TX_ACK,
        ST_WAIT_ACK,
        TX_MAC_ACK_US,
        NetworkBuffersV67,
        SimDimsV67,
        wp,
    )

    # The network simulation is forward-only; learner gradients are PyTorch.
    # Avoid compiling unused Warp adjoints for the large event kernel.
    wp.set_module_options({"enable_backward": False})
    from zhang_xue.gpu.kernels.routing_v312 import (
        _v312_hello_due, _v315_purge_dsdv, _v315_ctrl_pop,
        _v315_snapshot_hello,
    )

    from .mac_storage_v383 import _queued_app_ack_slot_v389, _drop_source_pending_v402
    @wp.func
    def _neighbor82_frame_expired_v402(nb_now: wp.array(dtype=wp.int32),nb_q_expiry: wp.array3d(dtype=wp.int32),
            dims:SimDimsV67,e:int,tx:int,slot:int)->int:
        return int(dims.neighbor82_v377!=0 and nb_now[e]>=nb_q_expiry[e,tx,slot])

    from .event_queue_v383 import (_select_routable_slot_v67, _v319_dsdv_poll_waiting_list, _arm_idle_v67, _frame_airtime_v67, _carry_airtime_v67, _v316_direct_ack_airtime_carry, _v316_start_source_direct_ack, _v316_finish_source_direct_ack, _v324_enqueue_source_phy_ack)

    @wp.func(inline=False)
    def _finish_tx_v67(
        nv_0: NV418_finish_tx_v67_0,nv_1: NV418_finish_tx_v67_1,nv_2: NV418_finish_tx_v67_2,nv_3: NV418_finish_tx_v67_3,nv_4: NV418_finish_tx_v67_4,nv_5: NV418_finish_tx_v67_5,nv_6: NV418_finish_tx_v67_6,nv_7: NV418_finish_tx_v67_7, dims: SimDimsV67, e: int, tx: int,
        noise_w: float, snr_th: float,
    ):
        st = int(nv_6.state[e, tx])
        if dims.overlap_weighted_sinr_optin != 0:
            # Include final time slice while tx still actively interferes.
            for rx in range(dims.n_radio):
                if int(nv_6.rx_lock[e, rx]) >= 0:
                    _flush_rx_interf_v307(nv_6.rx_interf_energy,nv_6.rx_interf_inst,nv_6.rx_interf_last_us,nv_6.rx_sig,nv_6.rx_sig_energy,e,rx,nv_3.now[e])
        finished_us=_frame_airtime_v67(nv_0.active_slot,nv_4.q_entries,nv_5.q_type,nv_6.state,dims,e,tx)
        nv_7.tx_airtime[e, tx] = nv_7.tx_airtime[e, tx] + finished_us
        # Classification MUST be independent of whether the actor learns
        # transmit power: otherwise ordinary HELLO/DATA is billed as PHY ACK.
        if st == ST_TX and nv_3.next_hop[e,tx] >= 0:
            # E2E ACK is a unicast control frame, not DATA. It stays in the
            # residual ACK airtime (and uses ack_tx_power_w), even when DATA
            # power learning is enabled. Classify only actual PKT_DATA here.
            slot=int(nv_0.active_slot[e,tx])
            if slot>=0 and int(nv_5.q_type[e,tx,slot])==PKT_DATA:
                nv_0.data_tx_airtime_us[e,tx] += finished_us
                if dims.data_power_control != 0:
                    nv_0.data_extra_energy_j[e,tx] += (nv_1.frame_tx_power[e,tx]-nv_7.tx_power_current[e])*(dims.pa_slope * 1.0e-6)*float(finished_us)
        if st == ST_TX and nv_3.next_hop[e,tx] < 0:
            nv_3.hello_tx_airtime_us[e,tx] += finished_us
            if dims.hello_power_control != 0:
                nv_2.hello_extra_energy_j[e,tx] += (nv_1.frame_tx_power[e,tx]-nv_7.tx_power_current[e]) * (dims.pa_slope * 1.0e-6) * float(finished_us)
        if dims.ack_power_control_v392 != 0:
            is_ack_frame=(st == ST_TX_ACK)
            if st == ST_TX and nv_3.next_hop[e,tx] >= 0:
                slot=int(nv_0.active_slot[e,tx])
                if slot >= 0 and int(nv_5.q_type[e,tx,slot]) == PKT_E2E_ACK:
                    is_ack_frame=True
            if is_ack_frame:
                nv_0.ack_extra_energy_j_v392[e,tx] += (
                    nv_1.frame_tx_power[e,tx]-nv_7.tx_power_current[e]
                )*(dims.pa_slope * 1.0e-6)*float(finished_us)
        nv_6.state[e, tx] = wp.int8(ST_IDLE)
        nv_0.deadline[e, tx] = NEVER_US
        if st == ST_TX_ACK:
            nh = int(nv_3.next_hop[e, tx])
            # ACK preambles lock every listener, including radios other than the
            # destination. Every matching lock must end with the physical frame.
            for rx in range(dims.n_radio):
                if dims.route_mode == 2:
                    if rx != nh:
                        continue
                elif int(nv_6.rx_lock[e, rx]) != tx or nv_6.rx_lock_direct_ack[e,rx] != wp.uint8(0):
                    continue
                sinr = nv_6.rx_sig[e, rx] / (noise_w + nv_6.rx_interf[e, rx])
                if dims.route_mode == 2:
                    sinr = _source_frame_sinr_v319(nv_5.radio_alive,nv_6.rx_interf_energy,nv_6.rx_rf_exposure_v383,dims,e,tx,rx,0,finished_us,noise_w,nv_1.gain,nv_1.frame_tx_power,nv_0.direct_ack_power_v392,nv_6.state,nv_7.tx_power_current[e])
                elif dims.overlap_weighted_sinr_optin != 0:
                    duration = wp.max(1.0, float(nv_6.rx_lock_dur_us[e,rx]))
                    sinr = nv_6.rx_sig_energy[e,rx] / (noise_w * duration + nv_6.rx_interf_energy[e,rx])
                ok = (dims.route_mode == 2 or nv_6.rx_corrupt[e, rx] == wp.uint8(0)) and (sinr >= snr_th) and (nv_1.gain[e, tx, rx] > 0.0)
                nv_6.rx_lock[e, rx] = wp.int8(-1)
                nv_6.rx_corrupt[e, rx] = wp.uint8(0)
                if dims.overlap_weighted_sinr_optin != 0:
                    nv_6.rx_lock_dur_us[e,rx] = 0
                    nv_6.rx_interf_energy[e,rx] = 0.0
                    nv_6.rx_sig_energy[e,rx] = 0.0
                    nv_6.rx_interf_inst[e,rx] = 0.0
                ack_match = int(0)
                if dims.decouple_wait_ack != 0:
                    if nv_7.wait_ack_deadline[e, rx] != NEVER_US and int(nv_7.wait_ack_pid[e, rx]) == int(nv_0.ack_pid[e, tx]):
                        ack_match = 1
                elif int(nv_6.state[e, rx]) == ST_WAIT_ACK and int(nv_7.tx_pkt_id[e, rx]) == int(nv_0.ack_pid[e, tx]):
                    ack_match = 1
                if dims.radio_listen_energy != 0 and dims.route_mode != 2 and rx == nh and ok:
                    nv_6.rx_decoded_airtime_us[e,rx] += finished_us
                if rx == nh and ok and ack_match != 0:
                    if dims.decouple_wait_ack != 0:
                        nv_7.wait_ack_deadline[e, nh] = NEVER_US
                        nv_7.wait_ack_pid[e, nh] = -1
                        nv_7.wait_ack_nh[e, nh] = wp.int8(-1)
                        nv_1.frozen[e, nh] = wp.uint8(0)
                        nv_0.backoff_rem[e, nh] = 0
                        nv_0.backoff_rem[e, nh + dims.n_radio] = 0
                    else:
                        nv_6.state[e, nh] = wp.int8(ST_IDLE)
                        nv_0.deadline[e, nh] = NEVER_US
                    nv_5.retries[e, nh] = wp.uint8(0)
                    slot = int(nv_0.active_slot[e, nh])
                    if slot >= 0:
                        for pos in range(int(nv_4.q_count[e, nh])):
                            if int(nv_4.q_order[e, nh, pos]) == slot:
                                _qpop_pos_v67(nv_4.q_count,nv_4.q_order,nv_5.q_used, e, nh, pos)
                                break
                    nv_0.active_slot[e, nh] = wp.int16(-1)
                    wp.atomic_add(nv_7.stats_mac_ack, e, 1)
            if dims.overlap_weighted_sinr_optin != 0:
                _refresh_interf_v307(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_1.dsdv_purge_due,nv_1.frame_tx_power,nv_1.gain,nv_3.now,nv_5.radio_alive,nv_6.rx_interf_inst,nv_6.rx_lock,nv_6.rx_lock_direct_ack,nv_6.state,dims,e,nv_7.tx_power_current[e])
            return

        slot = int(nv_0.active_slot[e, tx])
        is_hello = 1 if slot < 0 else 0
        nh = int(nv_3.next_hop[e, tx])
        # V408 D4-01: decide expiry ONCE per transmitted frame; an expired
        # Neighbor82 unicast must never arm a phantom PHY ACK timeout.
        expired_n82 = int(is_hello == 0 and slot >= 0 and
                         _neighbor82_frame_expired_v402(nv_3.now,nv_4.q_expiry,dims,e,tx,slot) != 0)
        for rx in range(dims.n_radio):
            if rx == tx:
                continue
            if dims.route_mode == 2:
                if is_hello == 0 and rx != nh:
                    continue
            elif int(nv_6.rx_lock[e, rx]) != tx or nv_6.rx_lock_direct_ack[e,rx] != wp.uint8(0):
                continue
            sinr = nv_6.rx_sig[e, rx] / (noise_w + nv_6.rx_interf[e, rx])
            if dims.route_mode == 2:
                sinr = _source_frame_sinr_v319(nv_5.radio_alive,nv_6.rx_interf_energy,nv_6.rx_rf_exposure_v383,dims,e,tx,rx,0,finished_us,noise_w,nv_1.gain,nv_1.frame_tx_power,nv_0.direct_ack_power_v392,nv_6.state,nv_7.tx_power_current[e])
            elif dims.overlap_weighted_sinr_optin != 0:
                duration = wp.max(1.0, float(nv_6.rx_lock_dur_us[e,rx]))
                sinr = nv_6.rx_sig_energy[e,rx] / (noise_w * duration + nv_6.rx_interf_energy[e,rx])
            ok = (dims.route_mode == 2 or nv_6.rx_corrupt[e, rx] == wp.uint8(0)) and (sinr >= snr_th) and (nv_1.gain[e, tx, rx] > 0.0)
            nv_6.rx_lock[e, rx] = wp.int8(-1)
            nv_6.rx_corrupt[e, rx] = wp.uint8(0)
            if dims.overlap_weighted_sinr_optin != 0:
                nv_6.rx_lock_dur_us[e,rx] = 0
                nv_6.rx_interf_energy[e,rx] = 0.0
                nv_6.rx_sig_energy[e,rx] = 0.0
                nv_6.rx_interf_inst[e,rx] = 0.0
            if not ok:
                continue
            if dims.radio_listen_energy != 0 and dims.route_mode != 2:
                nv_6.rx_decoded_airtime_us[e,rx] += finished_us
            if is_hello == 1:
                _handle_hello_v67(NV418_handle_hello_v67_0(dsdv_active_trigger_id=nv_1.dsdv_active_trigger_id,dsdv_control_enqueued=nv_1.dsdv_control_enqueued,dsdv_control_lost=nv_1.dsdv_control_lost,dsdv_ctrl_arrival=nv_1.dsdv_ctrl_arrival,dsdv_ctrl_count=nv_1.dsdv_ctrl_count,dsdv_ctrl_head=nv_1.dsdv_ctrl_head,dsdv_ctrl_ids=nv_1.dsdv_ctrl_ids,dsdv_last_nh=nv_1.dsdv_last_nh,dsdv_seen_ids=nv_1.dsdv_seen_ids,dsdv_trigger_rebroadcast=nv_1.dsdv_trigger_rebroadcast,dsdv_trigger_rx=nv_1.dsdv_trigger_rx,hello_active_at_us=nv_2.hello_active_at_us,hello_active_pose=nv_2.hello_active_pose,hello_active_xyz=nv_2.hello_active_xyz,hello_dv_dist=nv_2.hello_dv_dist,hello_dv_hop=nv_2.hello_dv_hop,hello_dv_mask=nv_2.hello_dv_mask,hello_dv_seq=nv_2.hello_dv_seq),NV418_handle_hello_v67_1(hello_pending=nv_2.hello_pending,hello_rng=nv_2.hello_rng,hello_rx_at_us=nv_2.hello_rx_at_us,hello_rx_pose=nv_3.hello_rx_pose,hello_rx_xyz=nv_3.hello_rx_xyz,now=nv_3.now,overflow=nv_3.overflow,radio_alive=nv_5.radio_alive,route_dist=nv_5.route_dist,route_expiry=nv_5.route_expiry,route_hop=nv_5.route_hop,route_mask=nv_5.route_mask,route_seq=nv_5.route_seq,route_xyz=nv_5.route_xyz,stats_control_generated_v312=nv_6.stats_control_generated_v312,tx_arrival_next=nv_7.tx_arrival_next), dims, e, rx, tx)
                continue
            if rx != nh:
                continue
            # UavNetSim Greedy/DSDV relay convention: ACK only after the
            # destination has received the frame or the relay has admitted it.
            # This is a simulator-defined hop admission ACK (NOT general
            # IEEE 802.11 MAC ownership/custody semantics).
            dst = int(nv_4.q_dst[e, tx, slot])
            src = int(nv_5.q_src[e, tx, slot])
            seq = int(nv_5.q_seq[e, tx, slot])
            ptype = int(nv_5.q_type[e, tx, slot])
            ack_eligible = int(0)
            if expired_n82!=0:
                # Count TTL once when retiring the original TX below,
                # independent of whether a receiver decoded the RF frame.
                pass
            elif dims.route_mode != 2 and nv_3.now[e] >= nv_4.q_expiry[e, tx, slot]:
                # Keep historical PHY ACK for an already decoded but expired
                # application frame. This explicitly does NOT imply custody.
                wp.atomic_add(nv_7.stats_ttl, e, 1)
                ack_eligible = 1
            elif dims.route_mode != 0 and ptype == PKT_DATA and int(nv_5.q_upstream_ttl[e, tx, slot]) >= dims.n_radio + 1:
                # entities/drone.py source: drop at TTL >= n_drones+1.
                # No app delivery and no ACK (a MAC retry may follow).
                wp.atomic_add(nv_7.stats_ttl, e, 1)
            elif dst == rx:
                if ptype == PKT_DATA:
                    _deliver_data_v67(NV418_deliver_data_v67_0(active_slot=nv_0.active_slot,delivered_ptr=nv_0.delivered_ptr,delivered_seq=nv_0.delivered_seq,dsdv_delivered_bitmap=nv_1.dsdv_delivered_bitmap,frozen=nv_1.frozen,gcs_last_rx_us=nv_1.gcs_last_rx_us,gcs_latest=nv_2.gcs_latest,gcs_max_gain_v364=nv_2.gcs_max_gain_v364,gcs_max_neg_hwm=nv_2.gcs_max_neg_hwm,gcs_max_pos_hwm=nv_2.gcs_max_pos_hwm,gcs_novel_evidence_v362=nv_2.gcs_novel_evidence_v362,gcs_trigger_gen=nv_2.gcs_trigger_gen,gcs_trigger_rx_us=nv_2.gcs_trigger_rx_us,hello_rng=nv_2.hello_rng,ledger_gen=nv_3.ledger_gen,ledger_neg=nv_3.ledger_neg,ledger_pos=nv_3.ledger_pos,ledger_rx_age_s=nv_3.ledger_rx_age_s),NV418_deliver_data_v67_1(mission_epoch_us=nv_3.mission_epoch_us,next_pid=nv_3.next_pid,now=nv_3.now,overflow=nv_3.overflow,pdr_cohort_v308_enabled=nv_3.pdr_cohort_v308_enabled,pdr_expiry=nv_3.pdr_expiry,pdr_expiry_v308=nv_3.pdr_expiry_v308,pdr_gcs_received=nv_3.pdr_gcs_received,pdr_invalid=nv_3.pdr_invalid,pdr_offer_idx=nv_3.pdr_offer_idx,pdr_seq=nv_4.pdr_seq,pdr_seq_v308=nv_4.pdr_seq_v308,peer_max_gain_v364=nv_4.peer_max_gain_v364,peer_novel_evidence_v364=nv_4.peer_novel_evidence_v364,pending_dst=nv_4.pending_dst,pending_entries=nv_4.pending_entries,pending_expiry=nv_4.pending_expiry,pending_seq=nv_4.pending_seq),NV418_deliver_data_v67_2(pending_valid=nv_4.pending_valid,q_arrival=nv_4.q_arrival,q_count=nv_4.q_count,q_dst=nv_4.q_dst,q_entries=nv_4.q_entries,q_expiry=nv_4.q_expiry,q_hops=nv_4.q_hops,q_order=nv_4.q_order,q_pid=nv_4.q_pid,q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type,q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,q_visited=nv_5.q_visited,q_word0=nv_5.q_word0,q_word1=nv_5.q_word1,source_bench_delivered=nv_6.source_bench_delivered),NV418_deliver_data_v67_3(source_bench_enabled=nv_6.source_bench_enabled,state=nv_6.state,stats_drop=nv_6.stats_drop,stats_gcs=nv_7.stats_gcs,stats_gcs_delivery_bits_v312=nv_7.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=nv_7.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=nv_7.stats_gcs_hops_v312,stats_peer=nv_7.stats_peer,tx_arrival_next=nv_7.tx_arrival_next), dims, e, rx, tx, slot, src, seq,int(nv_0.backoff_rem[e,rx+dims.n_radio]))
                else:
                    _deliver_e2e_ack_v67(nv_0.ack_origin_gen,nv_0.delivered_ack_ptr,nv_0.delivered_ack_seq,nv_3.now,nv_4.pending_dst,nv_4.pending_entries,nv_4.pending_expiry,nv_4.pending_seq,nv_4.pending_valid,nv_4.pending_word0,nv_6.stats_e2e, dims, e, rx, src, seq)
                ack_eligible = 1
            else:
                hops=wp.min(255,int(nv_4.q_hops[e,tx,slot])+1)
                vis=nv_5.q_visited[e,tx,slot]
                # Upstream SimPy DSDV relays every decoded DATA (TTL limits
                # in the preceding branch). Independent mission OneHop
                # explicitly forbids transit even with DSDV's mode-2 MAC.
                # Do NOT infer this profile from source_bench_enabled: source
                # packet-trace tests can leave that generator flag disabled.
                source_dsdv=(dims.route_mode==2 and dims.neighbor82_v377==0
                    and dims.mission_one_hop_guard_v396==0 and ptype==PKT_DATA)
                visited_blocked=(vis & (wp.uint32(1)<<wp.uint32(rx)))!=wp.uint32(0)
                allow_relay=(source_dsdv or (dims.neighbor82_v377==0
                    and hops<=dims.max_hops and not visited_blocked))
                if allow_relay:
                    hop_pid = nv_4.q_pid[e, tx, slot]
                    seen = int(0)
                    for k in range(16):
                        if nv_5.received_pid[e, rx, k] == hop_pid:
                            seen = 1
                            break
                    if seen != 0 and dims.route_mode != 2:
                        # Legacy extension deduplicates hop admission.
                        # Original UavNetSim DSDV packet_reception(DATA)
                        # enqueues EVERY successfully decoded retransmission,
                        # including duplicates. Do not silently omit forwarded
                        # DATA after an upstream MAC ACK was corrupted.
                        ack_eligible = 1
                    else:
                        ent = int(nv_4.q_entries[e, tx, slot])
                        ns = int(-1)
                        if ptype == PKT_E2E_ACK:
                            ns = _queued_app_ack_slot_v389(nv_0.active_slot,nv_3.now,nv_4.q_count,nv_4.q_dst,nv_4.q_expiry,nv_4.q_order,nv_5.q_seq,nv_5.q_src,nv_5.q_type,nv_5.q_used, dims, e, rx, src, dst, seq)
                        if ns >= 0:
                            # A coalesced frame already has custody. Keep its
                            # original channel, expiry, identity and queue rank.
                            ack_eligible = 1
                        else:
                            preserve_pid=dims.route_mode==2 and ptype==PKT_DATA
                            ns = _qpush_v67(
                                NV411_qpush_v67_0(active_slot=nv_0.active_slot,frozen=nv_1.frozen,hello_rng=nv_2.hello_rng,now=nv_3.now,pdr_cohort_v308_enabled=nv_3.pdr_cohort_v308_enabled,pdr_expiry=nv_3.pdr_expiry,pdr_expiry_v308=nv_3.pdr_expiry_v308,pdr_offer_idx=nv_3.pdr_offer_idx,pdr_seq=nv_4.pdr_seq,pdr_seq_v308=nv_4.pdr_seq_v308,pending_dst=nv_4.pending_dst,pending_entries=nv_4.pending_entries,pending_expiry=nv_4.pending_expiry,pending_seq=nv_4.pending_seq,pending_valid=nv_4.pending_valid),NV411_qpush_v67_1(q_arrival=nv_4.q_arrival,q_count=nv_4.q_count,q_dst=nv_4.q_dst,q_entries=nv_4.q_entries,q_expiry=nv_4.q_expiry,q_hops=nv_4.q_hops,q_order=nv_4.q_order,q_pid=nv_4.q_pid,q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type,q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,q_visited=nv_5.q_visited,state=nv_6.state),NV411_qpush_v67_2(stats_drop=nv_6.stats_drop,tx_arrival_next=nv_7.tx_arrival_next), dims, e, rx, ptype,
                                (nv_4.q_pid[e,tx,slot] if preserve_pid else nv_3.next_pid[e]),
                                src, dst, seq,
                                nv_4.q_expiry[e, tx, slot],
                                (vis | (wp.uint32(1) << wp.uint32(rx))) & dims.node_mask_all,
                                hops, ent,int(nv_0.backoff_rem[e,rx+dims.n_radio]),
                            )
                            if ns >= 0:
                                nv_4.q_expiry[e,rx,ns + 2*dims.q_cap] = nv_4.q_expiry[e,tx,slot + 2*dims.q_cap]
                                nv_4.q_expiry[e,rx,ns + 3*dims.q_cap] = nv_4.q_expiry[e,tx,slot + 3*dims.q_cap]
                                if dims.route_mode != 0 and ptype == PKT_DATA:
                                    nv_5.q_upstream_ttl[e, rx, ns] = nv_5.q_upstream_ttl[e, tx, slot]
                                if not preserve_pid:
                                    nv_3.next_pid[e] = nv_3.next_pid[e] + 1
                        if ns >= 0:
                            ptr = int(nv_5.received_ptr[e, rx])
                            nv_5.received_pid[e, rx, ptr] = hop_pid
                            nv_5.received_ptr[e, rx] = wp.uint8((ptr + 1) & 15)
                            if ptype == PKT_DATA:
                                for k in range(ent):
                                    nv_5.q_word0[e, rx, ns, k] = nv_5.q_word0[e, tx, slot, k]
                                    nv_5.q_word1[e, rx, ns, k] = nv_5.q_word1[e, tx, slot, k]
                            ack_eligible = 1
                else:
                    if (vis & (wp.uint32(1) << wp.uint32(rx))) != wp.uint32(0):
                        wp.atomic_add(nv_7.stats_loop, e, 1)
                    else:
                        wp.atomic_add(nv_7.stats_ttl, e, 1)
            if ack_eligible != 0:
                rst = int(nv_6.state[e, rx])
                if dims.route_mode == 2:
                    # Network layer ACK is transmitted directly through PHY.
                    # A source-compatible ACK is independent of the DATA MAC
                    # channel resource, including when sender is already TX.
                    _v324_enqueue_source_phy_ack(
                        nv_0.direct_ack_dst,nv_0.direct_ack_due,nv_0.direct_ack_end,nv_0.direct_ack_pid,nv_1.dsdv_purge_due,nv_3.now,nv_3.overflow, dims, e, rx, tx, int(nv_4.q_pid[e,tx,slot]),
                        int(nv_1.dsdv_purge_due[e,tx+2*dims.n_radio]),
                    )
                elif rst == ST_IDLE or rst == ST_DIFS or rst == ST_BACKOFF:
                    if rst == ST_BACKOFF:
                        rem = nv_0.deadline[e, rx] - nv_3.now[e]
                        nv_0.backoff_rem[e, rx] = rem if rem > 0 else 0
                        nv_1.frozen[e, rx] = wp.uint8(1)
                    nv_0.ack_dst[e, rx] = wp.int8(tx)
                    nv_0.ack_pid[e, rx] = nv_4.q_pid[e, tx, slot]
                    nv_1.dsdv_purge_due[e,rx + 4*dims.n_radio] = nv_1.dsdv_purge_due[e,tx + 2*dims.n_radio]
                    nv_6.state[e, rx] = wp.int8(ST_SIFS)
                    nv_0.deadline[e, rx] = nv_3.now[e] + dims.sifs_us

        if dims.overlap_weighted_sinr_optin != 0:
            _refresh_interf_v307(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_1.dsdv_purge_due,nv_1.frame_tx_power,nv_1.gain,nv_3.now,nv_5.radio_alive,nv_6.rx_interf_inst,nv_6.rx_lock,nv_6.rx_lock_direct_ack,nv_6.state,dims,e,nv_7.tx_power_current[e])
        if is_hello != 0 and dims.route_mode == 2:
            # Broadcast mac_send completes at HELLO TX end; feed_packet then
            # resumes its 10us polling coroutine from this completion time.
            nv_1.dsdv_feed_poll_phase[e,tx]=wp.uint8(nv_3.now[e] % DSDV_FEED_POLL_US)
        if is_hello == 0:
            if expired_n82!=0:
                # Current expired TX cannot have generated a new downstream E2E ACK.
                # Only earlier admitted attempts justify Neighbor82's pending grace.
                if (int(nv_5.q_type[e,tx,slot])==PKT_DATA and int(nv_5.q_src[e,tx,slot])==tx
                        and int(nv_5.q_upstream_ttl[e,tx,slot])>0):
                    nv_5.q_upstream_ttl[e,tx,slot]=wp.uint16(int(nv_5.q_upstream_ttl[e,tx,slot])-1)
                _drop_source_pending_v402(nv_3.now,nv_4.pending_dst,nv_4.pending_entries,nv_4.pending_expiry,nv_4.pending_seq,nv_4.pending_valid,nv_4.q_dst,nv_5.q_seq,nv_5.q_src,nv_5.q_type,nv_5.q_upstream_ttl,dims,e,tx,slot)
                for pos in range(int(nv_4.q_count[e,tx])):
                    if int(nv_4.q_order[e,tx,pos])==slot:
                        _qpop_pos_v67(nv_4.q_count,nv_4.q_order,nv_5.q_used,e,tx,pos)
                        break
                nv_0.active_slot[e,tx]=wp.int16(-1)
                nv_5.retries[e,tx]=wp.uint8(0)
                nv_1.frozen[e,tx]=wp.uint8(0)
                nv_0.backoff_rem[e,tx]=0
                nv_0.backoff_rem[e,tx+dims.n_radio]=0
                nv_3.next_hop[e,tx]=wp.int8(-1)
                nv_7.tx_pkt_id[e,tx]=-1
                nv_7.wait_ack_deadline[e,tx]=NEVER_US
                nv_7.wait_ack_pid[e,tx]=-1
                nv_7.wait_ack_nh[e,tx]=wp.int8(-1)
                nv_6.state[e,tx]=wp.int8(ST_IDLE)
                nv_0.deadline[e,tx]=NEVER_US
                wp.atomic_add(nv_7.stats_ttl,e,1)
                return
            if dims.route_mode == 2 and int(nv_5.retries[e,tx]) == 0:
                # Source Drone.feed_packet() is blocked only on its own
                # initial packet_coming(mac_send); a retry is originated by
                # CsmaCa.wait_ack() and DOES NOT block or reset the continuing
                # feed_packet() coroutine's 10us polling phase. Source SimPy
                # instrumentation showed node1 polling 1502,1512,...,2202us
                # through a retransmitted packet at 1752..2064us.
                nv_1.dsdv_feed_poll_phase[e, tx] = wp.uint8(
                    (nv_3.now[e] + dims.sifs_us + TX_MAC_ACK_US) % DSDV_FEED_POLL_US
                )
            if dims.decouple_wait_ack != 0:
                nv_7.wait_ack_deadline[e, tx] = nv_3.now[e] + dims.ack_timeout_us
                nv_7.wait_ack_pid[e, tx] = nv_7.tx_pkt_id[e, tx]
                nv_7.wait_ack_nh[e, tx] = nv_3.next_hop[e, tx]
            else:
                nv_6.state[e, tx] = wp.int8(ST_WAIT_ACK)
                nv_0.deadline[e, tx] = nv_3.now[e] + dims.ack_timeout_us

