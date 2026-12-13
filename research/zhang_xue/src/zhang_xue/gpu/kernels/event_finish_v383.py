"""v6.7/v7.1 Parameterized Warp CSMA/CA Discrete-Event Step Kernel."""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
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
        s: wp.ref[NetworkBuffersV67], dims: SimDimsV67, e: int, tx: int,
        noise_w: float, snr_th: float,
    ):
        st = int(s.state[e, tx])
        if dims.overlap_weighted_sinr_optin != 0:
            # Include final time slice while tx still actively interferes.
            for rx in range(dims.n_radio):
                if int(s.rx_lock[e, rx]) >= 0:
                    _flush_rx_interf_v307(s.rx_interf_energy,s.rx_interf_inst,s.rx_interf_last_us,s.rx_sig,s.rx_sig_energy,e,rx,s.now[e])
        finished_us=_frame_airtime_v67(s.active_slot,s.q_entries,s.q_type,s.state,dims,e,tx)
        s.tx_airtime[e, tx] = s.tx_airtime[e, tx] + finished_us
        # Classification MUST be independent of whether the actor learns
        # transmit power: otherwise ordinary HELLO/DATA is billed as PHY ACK.
        if st == ST_TX and s.next_hop[e,tx] >= 0:
            # E2E ACK is a unicast control frame, not DATA. It stays in the
            # residual ACK airtime (and uses ack_tx_power_w), even when DATA
            # power learning is enabled. Classify only actual PKT_DATA here.
            slot=int(s.active_slot[e,tx])
            if slot>=0 and int(s.q_type[e,tx,slot])==PKT_DATA:
                s.data_tx_airtime_us[e,tx] += finished_us
                if dims.data_power_control != 0:
                    s.data_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e])*(dims.pa_slope * 1.0e-6)*float(finished_us)
        if st == ST_TX and s.next_hop[e,tx] < 0:
            s.hello_tx_airtime_us[e,tx] += finished_us
            if dims.hello_power_control != 0:
                s.hello_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e]) * (dims.pa_slope * 1.0e-6) * float(finished_us)
        if dims.ack_power_control_v392 != 0:
            is_ack_frame=(st == ST_TX_ACK)
            if st == ST_TX and s.next_hop[e,tx] >= 0:
                slot=int(s.active_slot[e,tx])
                if slot >= 0 and int(s.q_type[e,tx,slot]) == PKT_E2E_ACK:
                    is_ack_frame=True
            if is_ack_frame:
                s.ack_extra_energy_j_v392[e,tx] += (
                    s.frame_tx_power[e,tx]-s.tx_power_current[e]
                )*(dims.pa_slope * 1.0e-6)*float(finished_us)
        s.state[e, tx] = wp.int8(ST_IDLE)
        s.deadline[e, tx] = NEVER_US
        if st == ST_TX_ACK:
            nh = int(s.next_hop[e, tx])
            # ACK preambles lock every listener, including radios other than the
            # destination. Every matching lock must end with the physical frame.
            for rx in range(dims.n_radio):
                if dims.route_mode == 2:
                    if rx != nh:
                        continue
                elif int(s.rx_lock[e, rx]) != tx or s.rx_lock_direct_ack[e,rx] != wp.uint8(0):
                    continue
                sinr = s.rx_sig[e, rx] / (noise_w + s.rx_interf[e, rx])
                if dims.route_mode == 2:
                    sinr = _source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,dims,e,tx,rx,0,finished_us,noise_w)
                elif dims.overlap_weighted_sinr_optin != 0:
                    duration = wp.max(1.0, float(s.rx_lock_dur_us[e,rx]))
                    sinr = s.rx_sig_energy[e,rx] / (noise_w * duration + s.rx_interf_energy[e,rx])
                ok = (dims.route_mode == 2 or s.rx_corrupt[e, rx] == wp.uint8(0)) and (sinr >= snr_th) and (s.gain[e, tx, rx] > 0.0)
                s.rx_lock[e, rx] = wp.int8(-1)
                s.rx_corrupt[e, rx] = wp.uint8(0)
                if dims.overlap_weighted_sinr_optin != 0:
                    s.rx_lock_dur_us[e,rx] = 0
                    s.rx_interf_energy[e,rx] = 0.0
                    s.rx_sig_energy[e,rx] = 0.0
                    s.rx_interf_inst[e,rx] = 0.0
                ack_match = int(0)
                if dims.decouple_wait_ack != 0:
                    if s.wait_ack_deadline[e, rx] != NEVER_US and int(s.wait_ack_pid[e, rx]) == int(s.ack_pid[e, tx]):
                        ack_match = 1
                elif int(s.state[e, rx]) == ST_WAIT_ACK and int(s.tx_pkt_id[e, rx]) == int(s.ack_pid[e, tx]):
                    ack_match = 1
                if dims.radio_listen_energy != 0 and dims.route_mode != 2 and rx == nh and ok:
                    s.rx_decoded_airtime_us[e,rx] += finished_us
                if rx == nh and ok and ack_match != 0:
                    if dims.decouple_wait_ack != 0:
                        s.wait_ack_deadline[e, nh] = NEVER_US
                        s.wait_ack_pid[e, nh] = -1
                        s.wait_ack_nh[e, nh] = wp.int8(-1)
                        s.frozen[e, nh] = wp.uint8(0)
                        s.backoff_rem[e, nh] = 0
                        s.backoff_rem[e, nh + dims.n_radio] = 0
                    else:
                        s.state[e, nh] = wp.int8(ST_IDLE)
                        s.deadline[e, nh] = NEVER_US
                    s.retries[e, nh] = wp.uint8(0)
                    slot = int(s.active_slot[e, nh])
                    if slot >= 0:
                        for pos in range(int(s.q_count[e, nh])):
                            if int(s.q_order[e, nh, pos]) == slot:
                                _qpop_pos_v67(s.q_count,s.q_order,s.q_used, e, nh, pos)
                                break
                    s.active_slot[e, nh] = wp.int16(-1)
                    wp.atomic_add(s.stats_mac_ack, e, 1)
            if dims.overlap_weighted_sinr_optin != 0:
                _refresh_interf_v307(s.direct_ack_end,s.direct_ack_power_v392,s.dsdv_purge_due,s.frame_tx_power,s.gain,s.now,s.radio_alive,s.rx_interf_inst,s.rx_lock,s.rx_lock_direct_ack,s.state,dims,e,s.tx_power_current[e])
            return

        slot = int(s.active_slot[e, tx])
        is_hello = 1 if slot < 0 else 0
        nh = int(s.next_hop[e, tx])
        # V408 D4-01: decide expiry ONCE per transmitted frame; an expired
        # Neighbor82 unicast must never arm a phantom PHY ACK timeout.
        expired_n82 = int(is_hello == 0 and slot >= 0 and
                         _neighbor82_frame_expired_v402(s.now,s.q_expiry,dims,e,tx,slot) != 0)
        for rx in range(dims.n_radio):
            if rx == tx:
                continue
            if dims.route_mode == 2:
                if is_hello == 0 and rx != nh:
                    continue
            elif int(s.rx_lock[e, rx]) != tx or s.rx_lock_direct_ack[e,rx] != wp.uint8(0):
                continue
            sinr = s.rx_sig[e, rx] / (noise_w + s.rx_interf[e, rx])
            if dims.route_mode == 2:
                sinr = _source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,dims,e,tx,rx,0,finished_us,noise_w)
            elif dims.overlap_weighted_sinr_optin != 0:
                duration = wp.max(1.0, float(s.rx_lock_dur_us[e,rx]))
                sinr = s.rx_sig_energy[e,rx] / (noise_w * duration + s.rx_interf_energy[e,rx])
            ok = (dims.route_mode == 2 or s.rx_corrupt[e, rx] == wp.uint8(0)) and (sinr >= snr_th) and (s.gain[e, tx, rx] > 0.0)
            s.rx_lock[e, rx] = wp.int8(-1)
            s.rx_corrupt[e, rx] = wp.uint8(0)
            if dims.overlap_weighted_sinr_optin != 0:
                s.rx_lock_dur_us[e,rx] = 0
                s.rx_interf_energy[e,rx] = 0.0
                s.rx_sig_energy[e,rx] = 0.0
                s.rx_interf_inst[e,rx] = 0.0
            if not ok:
                continue
            if dims.radio_listen_energy != 0 and dims.route_mode != 2:
                s.rx_decoded_airtime_us[e,rx] += finished_us
            if is_hello == 1:
                _handle_hello_v67(s, dims, e, rx, tx)
                continue
            if rx != nh:
                continue
            # UavNetSim Greedy/DSDV relay convention: ACK only after the
            # destination has received the frame or the relay has admitted it.
            # This is a simulator-defined hop admission ACK (NOT general
            # IEEE 802.11 MAC ownership/custody semantics).
            dst = int(s.q_dst[e, tx, slot])
            src = int(s.q_src[e, tx, slot])
            seq = int(s.q_seq[e, tx, slot])
            ptype = int(s.q_type[e, tx, slot])
            ack_eligible = int(0)
            if expired_n82!=0:
                # Count TTL once when retiring the original TX below,
                # independent of whether a receiver decoded the RF frame.
                pass
            elif dims.route_mode != 2 and s.now[e] >= s.q_expiry[e, tx, slot]:
                # Keep historical PHY ACK for an already decoded but expired
                # application frame. This explicitly does NOT imply custody.
                wp.atomic_add(s.stats_ttl, e, 1)
                ack_eligible = 1
            elif dims.route_mode != 0 and ptype == PKT_DATA and int(s.q_upstream_ttl[e, tx, slot]) >= dims.n_radio + 1:
                # entities/drone.py source: drop at TTL >= n_drones+1.
                # No app delivery and no ACK (a MAC retry may follow).
                wp.atomic_add(s.stats_ttl, e, 1)
            elif dst == rx:
                if ptype == PKT_DATA:
                    _deliver_data_v67(s, dims, e, rx, tx, slot, src, seq)
                else:
                    _deliver_e2e_ack_v67(s.ack_origin_gen,s.delivered_ack_ptr,s.delivered_ack_seq,s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.pending_word0,s.stats_e2e, dims, e, rx, src, seq)
                ack_eligible = 1
            else:
                hops=wp.min(255,int(s.q_hops[e,tx,slot])+1)
                vis=s.q_visited[e,tx,slot]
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
                    hop_pid = s.q_pid[e, tx, slot]
                    seen = int(0)
                    for k in range(16):
                        if s.received_pid[e, rx, k] == hop_pid:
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
                        ent = int(s.q_entries[e, tx, slot])
                        ns = int(-1)
                        if ptype == PKT_E2E_ACK:
                            ns = _queued_app_ack_slot_v389(s.now,s.q_count,s.q_dst,s.q_expiry,s.q_order,s.q_seq,s.q_src,s.q_type,s.q_used, dims, e, rx, src, dst, seq)
                        if ns >= 0:
                            # A coalesced frame already has custody. Keep its
                            # original channel, expiry, identity and queue rank.
                            ack_eligible = 1
                        else:
                            preserve_pid=dims.route_mode==2 and ptype==PKT_DATA
                            ns = _qpush_v67(
                                NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next), dims, e, rx, ptype,
                                (s.q_pid[e,tx,slot] if preserve_pid else s.next_pid[e]),
                                src, dst, seq,
                                s.q_expiry[e, tx, slot],
                                (vis | (wp.uint32(1) << wp.uint32(rx))) & dims.node_mask_all,
                                hops, ent,
                            )
                            if ns >= 0:
                                s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]
                                s.q_expiry[e,rx,ns + 3*dims.q_cap] = s.q_expiry[e,tx,slot + 3*dims.q_cap]
                                if dims.route_mode != 0 and ptype == PKT_DATA:
                                    s.q_upstream_ttl[e, rx, ns] = s.q_upstream_ttl[e, tx, slot]
                                if not preserve_pid:
                                    s.next_pid[e] = s.next_pid[e] + 1
                        if ns >= 0:
                            ptr = int(s.received_ptr[e, rx])
                            s.received_pid[e, rx, ptr] = hop_pid
                            s.received_ptr[e, rx] = wp.uint8((ptr + 1) & 15)
                            if ptype == PKT_DATA:
                                for k in range(ent):
                                    s.q_word0[e, rx, ns, k] = s.q_word0[e, tx, slot, k]
                                    s.q_word1[e, rx, ns, k] = s.q_word1[e, tx, slot, k]
                            ack_eligible = 1
                else:
                    if (vis & (wp.uint32(1) << wp.uint32(rx))) != wp.uint32(0):
                        wp.atomic_add(s.stats_loop, e, 1)
                    else:
                        wp.atomic_add(s.stats_ttl, e, 1)
            if ack_eligible != 0:
                rst = int(s.state[e, rx])
                if dims.route_mode == 2:
                    # Network layer ACK is transmitted directly through PHY.
                    # A source-compatible ACK is independent of the DATA MAC
                    # channel resource, including when sender is already TX.
                    _v324_enqueue_source_phy_ack(
                        s.direct_ack_dst,s.direct_ack_due,s.direct_ack_end,s.direct_ack_pid,s.dsdv_purge_due,s.now,s.overflow, dims, e, rx, tx, int(s.q_pid[e,tx,slot]),
                        int(s.dsdv_purge_due[e,tx+2*dims.n_radio]),
                    )
                elif rst == ST_IDLE or rst == ST_DIFS or rst == ST_BACKOFF:
                    if rst == ST_BACKOFF:
                        rem = s.deadline[e, rx] - s.now[e]
                        s.backoff_rem[e, rx] = rem if rem > 0 else 0
                        s.frozen[e, rx] = wp.uint8(1)
                    s.ack_dst[e, rx] = wp.int8(tx)
                    s.ack_pid[e, rx] = s.q_pid[e, tx, slot]
                    s.dsdv_purge_due[e,rx + 4*dims.n_radio] = s.dsdv_purge_due[e,tx + 2*dims.n_radio]
                    s.state[e, rx] = wp.int8(ST_SIFS)
                    s.deadline[e, rx] = s.now[e] + dims.sifs_us

        if dims.overlap_weighted_sinr_optin != 0:
            _refresh_interf_v307(s.direct_ack_end,s.direct_ack_power_v392,s.dsdv_purge_due,s.frame_tx_power,s.gain,s.now,s.radio_alive,s.rx_interf_inst,s.rx_lock,s.rx_lock_direct_ack,s.state,dims,e,s.tx_power_current[e])
        if is_hello != 0 and dims.route_mode == 2:
            # Broadcast mac_send completes at HELLO TX end; feed_packet then
            # resumes its 10us polling coroutine from this completion time.
            s.dsdv_feed_poll_phase[e,tx]=wp.uint8(s.now[e] % DSDV_FEED_POLL_US)
        if is_hello == 0:
            if expired_n82!=0:
                # Current expired TX cannot have generated a new downstream E2E ACK.
                # Only earlier admitted attempts justify Neighbor82's pending grace.
                if (int(s.q_type[e,tx,slot])==PKT_DATA and int(s.q_src[e,tx,slot])==tx
                        and int(s.q_upstream_ttl[e,tx,slot])>0):
                    s.q_upstream_ttl[e,tx,slot]=wp.uint16(int(s.q_upstream_ttl[e,tx,slot])-1)
                _drop_source_pending_v402(s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.q_dst,s.q_seq,s.q_src,s.q_type,s.q_upstream_ttl,dims,e,tx,slot)
                for pos in range(int(s.q_count[e,tx])):
                    if int(s.q_order[e,tx,pos])==slot:
                        _qpop_pos_v67(s.q_count,s.q_order,s.q_used,e,tx,pos)
                        break
                s.active_slot[e,tx]=wp.int16(-1)
                s.retries[e,tx]=wp.uint8(0)
                s.frozen[e,tx]=wp.uint8(0)
                s.backoff_rem[e,tx]=0
                s.backoff_rem[e,tx+dims.n_radio]=0
                s.next_hop[e,tx]=wp.int8(-1)
                s.tx_pkt_id[e,tx]=-1
                s.wait_ack_deadline[e,tx]=NEVER_US
                s.wait_ack_pid[e,tx]=-1
                s.wait_ack_nh[e,tx]=wp.int8(-1)
                s.state[e,tx]=wp.int8(ST_IDLE)
                s.deadline[e,tx]=NEVER_US
                wp.atomic_add(s.stats_ttl,e,1)
                return
            if dims.route_mode == 2 and int(s.retries[e,tx]) == 0:
                # Source Drone.feed_packet() is blocked only on its own
                # initial packet_coming(mac_send); a retry is originated by
                # CsmaCa.wait_ack() and DOES NOT block or reset the continuing
                # feed_packet() coroutine's 10us polling phase. Source SimPy
                # instrumentation showed node1 polling 1502,1512,...,2202us
                # through a retransmitted packet at 1752..2064us.
                s.dsdv_feed_poll_phase[e, tx] = wp.uint8(
                    (s.now[e] + dims.sifs_us + TX_MAC_ACK_US) % DSDV_FEED_POLL_US
                )
            if dims.decouple_wait_ack != 0:
                s.wait_ack_deadline[e, tx] = s.now[e] + dims.ack_timeout_us
                s.wait_ack_pid[e, tx] = s.tx_pkt_id[e, tx]
                s.wait_ack_nh[e, tx] = s.next_hop[e, tx]
            else:
                s.state[e, tx] = wp.int8(ST_WAIT_ACK)
                s.deadline[e, tx] = s.now[e] + dims.ack_timeout_us

