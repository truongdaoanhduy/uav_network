"""v6.7/v7.1 Parameterized Warp CSMA/CA Discrete-Event Step Kernel."""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383, ack_tx_w_v392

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
        _source_attempts_used_v395,
        _rand_slot_v67,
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

    @wp.func
    def _hello_first_v383(s:NetworkBuffersV67,dims:SimDimsV67,e:int,r:int,phys:int)->int:
        retry_owns=int(s.retries[e,r])>0 and int(s.active_slot[e,r])>=0
        head=int(s.dsdv_ctrl_head[e,r])
        return int(s.hello_pending[e,r]!=wp.uint8(0) and not retry_owns and
            (dims.route_mode!=2 or phys<0 or s.dsdv_ctrl_arrival[e,r,head]<s.q_arrival[e,r,phys]))

    @wp.func
    def _select_routable_slot_v67(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int, t_min: int,
    ) -> int:
        """Prune expired packets, prefer PKT_E2E_ACK, and keep unroutable packets (store-carry-forward)."""
        pos = int(0)
        while pos < int(s.q_count[e, r]):
            phys = int(s.q_order[e, r, pos])
            # Pinned Dsdv.check_waiting_list uses strict `now > expiry`.
            # Do not delete a source DSDV packet at the exact deadline;
            # it can be admitted to MAC when a route appears on that tick.
            expired=(s.q_expiry[e,r,phys]<t_min or
                     (s.q_expiry[e,r,phys]==t_min and
                      (dims.route_mode!=2 or s.q_expiry[e,r,phys+dims.q_cap]==0)))
            exhausted=(not expired and dims.route_mode==2 and
                       _source_attempts_used_v395(s,dims,e,r,phys,t_min)>=dims.max_retx)
            if expired or exhausted:
                if phys==int(s.active_slot[e,r]) or (
                    s.frozen[e,r]!=wp.uint8(0) and
                    s.backoff_rem[e,r+dims.n_radio]==int(s.q_pid[e,r,phys])):
                    if phys==int(s.active_slot[e,r]):
                        s.active_slot[e,r]=wp.int16(-1)
                        s.retries[e,r]=wp.uint8(0)
                    s.frozen[e,r]=wp.uint8(0)
                    s.backoff_rem[e,r]=0
                    s.backoff_rem[e,r+dims.n_radio]=0
                _qpop_pos_v67(s, e, r, pos)
                if expired:
                    wp.atomic_add(s.stats_ttl,e,1)
                else:
                    wp.atomic_add(s.stats_drop,e,1)
            else:
                pos = pos + 1
        cnt = int(s.q_count[e, r])
        # IEEE 802.11 MAC retransmission is of the SAME frame, not a fresh
        # application queue selection. Until ACK, expiry or retry exhaustion,
        # active_slot owns the retransmit even if a higher-priority E2E ACK
        # arrives meanwhile. This also prevents sharing one CW/retry count
        # across two different packets.
        active = int(s.active_slot[e, r])
        if int(s.retries[e, r]) > 0 and active >= 0:
            for p in range(cnt):
                phys = int(s.q_order[e, r, p])
                if phys == active:
                    dst = int(s.q_dst[e, r, phys])
                    if s.route_expiry[e, r, dst] > t_min and int(s.route_hop[e, r, dst]) >= 0:
                        return active
                    # The old route vanished: stop this MAC retry but keep
                    # the DATA packet in the store-carry-forward queue.
                    # Otherwise HELLO discovery is starved indefinitely.
                    break
            s.active_slot[e, r] = wp.int16(-1)
            s.retries[e, r] = wp.uint8(0)
            s.frozen[e, r] = wp.uint8(0)
            s.backoff_rem[e, r] = 0
            s.backoff_rem[e,r+dims.n_radio]=0
        best_pos = int(-1)
        for p in range(cnt):
            phys = int(s.q_order[e, r, p])
            if dims.route_mode == 2 and dims.neighbor82_v377 == 0 and s.q_expiry[e,r,phys+dims.q_cap] != 0:
                # Already in source DSDV waiting_list, do NOT start DATA
                # simply because a route becomes available mid-poll cycle.
                continue
            dst = int(s.q_dst[e, r, phys])
            nh = int(s.route_hop[e, r, dst]) if s.route_expiry[e, r, dst] > t_min else -1
            if nh < 0:
                if dims.route_mode == 2 and dims.neighbor82_v377 == 0:
                    s.q_expiry[e,r,phys+dims.q_cap] = s.dsdv_purge_due[e,r+dims.n_radio]
                continue
            if int(s.q_type[e, r, phys]) == PKT_E2E_ACK:
                _promote_pos_v67(s, e, r, p)
                return phys
            if best_pos < 0:
                best_pos = p
        if best_pos >= 0:
            phys = int(s.q_order[e, r, best_pos])
            _promote_pos_v67(s, e, r, best_pos)
            return phys
        return -1

    @wp.func
    def _v319_dsdv_poll_waiting_list(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int, t: int):
        """Source Dsdv.check_waiting_list every 0.6s independently of MAC.

        A packet is held even if DSDV learns a route between timer ticks.
        Its expiry and next-hop are checked at the tick, consistent with
        routing/dsdv/dsdv.py::check_waiting_list. The bounded FIFO remains a
        declared GPU capacity limitation vs Python unbounded waiting_list.
        """
        p = int(0)
        while p < int(s.q_count[e,r]):
            phys = int(s.q_order[e,r,p])
            waiting_due = s.q_expiry[e,r,phys+dims.q_cap]
            if waiting_due == 0:
                p += 1
                continue
            # Source DSDV waiting list discards only after, not at, expiry.
            if s.q_expiry[e,r,phys] < t:
                _qpop_pos_v67(s,e,r,p)
                wp.atomic_add(s.stats_ttl,e,1)
                continue
            dst = int(s.q_dst[e,r,phys])
            nh = int(s.route_hop[e,r,dst]) if s.route_expiry[e,r,dst] > t else -1
            if nh >= 0:
                # DSDV waiting_list moves the DATA back into the transmitting
                # queue at this polling instant. Its FIFO admission is NEW;
                # an already queued HELLO must not be overtaken.
                s.q_arrival[e,r,phys] = s.tx_arrival_next[e,r]
                s.tx_arrival_next[e,r] += 1
                s.q_expiry[e,r,phys+dims.q_cap] = 0
                # Moving from waiting_list back to transmitting_queue must
                # put the packet AFTER already queued DATA. Rearrange queue
                # order as well as the cross-type arrival ticket, otherwise
                # DATA admitted during route discovery gets overtaken.
                tail = int(s.q_count[e,r]) - 1
                for j in range(p,tail):
                    s.q_order[e,r,j] = s.q_order[e,r,j+1]
                s.q_order[e,r,tail] = wp.uint8(phys)
                # Do not advance p: next waiting entry shifted into p.
                # This terminates because returned packet now has tag==0.
                continue
            else:
                s.q_expiry[e,r,phys+dims.q_cap] = t + DSDV_WAITING_POLL_US
            p += 1

    @wp.func
    def _candidate_owner_pid_v395(s:NetworkBuffersV67,dims:SimDimsV67,e:int,r:int,t:int)->int:
        phys=_select_routable_slot_v67(s,dims,e,r,t) if int(s.q_count[e,r])>0 else -1
        if _hello_first_v383(s,dims,e,r,phys)!=0:
            return -1
        if phys>=0:
            pid=int(s.q_pid[e,r,phys])
            return pid if pid!=0 else -2
        return 0

    @wp.func
    def _candidate_exponent_v395(s:NetworkBuffersV67,dims:SimDimsV67,e:int,r:int,t:int)->int:
        phys=_select_routable_slot_v67(s,dims,e,r,t) if int(s.q_count[e,r])>0 else -1
        if _hello_first_v383(s,dims,e,r,phys)!=0 or phys<0:return 0
        exponent=int(s.retries[e,r]) if phys==int(s.active_slot[e,r]) else 0
        if dims.route_mode==2 and int(s.q_type[e,r,phys])==PKT_DATA:
            return wp.max(exponent,_source_attempts_used_v395(s,dims,e,r,phys,t))
        return exponent

    @wp.func
    def _arm_idle_v67(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int,
        t: int, tx_p: float, cca_th: float,
    ):
        if s.radio_alive[e, r] == wp.uint8(0) or int(s.state[e, r]) != ST_IDLE:
            return
        # V307: preserve stop-and-wait while allowing the radio to RX and send short ACKs.
        if dims.decouple_wait_ack != 0 and s.wait_ack_deadline[e, r] != NEVER_US:
            return
        if dims.route_mode == 2 and s.source_listen_poll_due[e,r + dims.n_radio] != NEVER_US:
            return
        retry_owns_slot = int(s.retries[e, r]) > 0 and int(s.active_slot[e, r]) >= 0
        has_work = 0 if retry_owns_slot else (1 if s.hello_pending[e, r] != wp.uint8(0) else 0)
        if has_work == 0 and int(s.q_count[e, r]) > 0:
            if _select_routable_slot_v67(s, dims, e, r, t) >= 0:
                has_work = 1
            elif s.hello_pending[e, r] != wp.uint8(0) and int(s.retries[e, r]) == 0:
                # _select_routable_slot may just have released a stale retry;
                # schedule the pending HELLO needed to rediscover a route.
                has_work = 1
        if has_work != 0 and _busy_v67(s, dims, e, r, tx_p, cca_th) == 0:
            s.state[e, r] = wp.int8(ST_DIFS)
            owner_pid=_candidate_owner_pid_v395(s,dims,e,r,t) if dims.route_mode==2 else 0
            same_owner=(s.frozen[e,r]!=wp.uint8(0) and owner_pid!=0
                        and s.backoff_rem[e,r+dims.n_radio]==owner_pid)
            feed_delay=int(0)
            if dims.route_mode==2 and int(s.retries[e,r])==0 and not same_owner:
                # UavNetSim mac/csma_ca.py: mac_send() survives a busy-channel
                # interrupt. A *frozen backoff* must resume immediately after
                # its next DIFS; it does NOT re-enter Drone.feed_packet() and
                # cannot incur another 10us source queue polling delay.
                # Feed-poll alignment applies to the initial MAC admission only.
                # ACK-timeout retransmits call packet_coming() directly and
                # must NOT pass this feed queue poll a second time.
                phase = int(s.dsdv_feed_poll_phase[e,r])
                # Warp integer remainder keeps the sign of a negative
                # dividend (unlike Python modulo): normalize before modulo.
                feed_delay = (phase - (t % DSDV_FEED_POLL_US) + DSDV_FEED_POLL_US) % DSDV_FEED_POLL_US
                if feed_delay == 0:
                    feed_delay = DSDV_FEED_POLL_US
            if dims.route_mode==2 and owner_pid!=0 and not same_owner:
                exponent=_candidate_exponent_v395(s,dims,e,r,t)
                if s.overflow[e]!=wp.uint8(0):
                    s.state[e,r]=wp.int8(ST_IDLE)
                    return
                s.backoff_rem[e,r]=_rand_slot_v67(s,dims,e,r,exponent)*dims.slot_us
                s.backoff_rem[e,r+dims.n_radio]=owner_pid
                s.frozen[e,r]=wp.uint8(1)
            elif not same_owner:
                s.frozen[e,r]=wp.uint8(0)
                s.backoff_rem[e,r]=0
                s.backoff_rem[e,r+dims.n_radio]=0
            s.deadline[e, r] = t + feed_delay + dims.difs_us

    @wp.func
    def _frame_airtime_v67(s: NetworkBuffersV67, dims: SimDimsV67, e: int, tx: int) -> int:
        if int(s.state[e, tx]) == ST_TX_ACK:
            return TX_MAC_ACK_US
        slot = int(s.active_slot[e, tx])
        if slot < 0:
            return NEIGHBOR82_TX_US if dims.neighbor82_v377 != 0 else (HELLO_V89_TX_US if dims.enable_peer_telemetry != 0 else UPSTREAM_HELLO_US)
        if int(s.q_type[e, tx, slot]) == PKT_E2E_ACK:
            return E2E_ACK_FRAME_US
        return dims.data_header_us + 32 * int(s.q_entries[e, tx, slot])

    @wp.func
    def _carry_airtime_v67(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int) -> int:
        if s.radio_alive[e, r] != wp.uint8(0):
            st = int(s.state[e, r])
            if st == ST_TX or st == ST_TX_ACK:
                duration = _frame_airtime_v67(s, dims, e, r)
                return wp.clamp(duration - (s.deadline[e, r] - s.now[e]), 0, duration)
        return 0

    @wp.func
    def _v316_direct_ack_airtime_carry(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int) -> int:
        """All source direct PHY ACK airtime sidecars billed independently."""
        if s.radio_alive[e,r] == wp.uint8(0):
            return 0
        billed = int(0)
        for k in range(SOURCE_PHY_ACK_CAP):
            index = r + k*dims.n_radio
            end = s.direct_ack_end[e,index]
            if end != NEVER_US:
                start = end - TX_MAC_ACK_US
                billed += wp.clamp(s.now[e]-start,0,TX_MAC_ACK_US)
        return billed

    @wp.func
    def _v316_start_source_direct_ack(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, tx: int, ack_slot: int,
        tx_p: float, cca_th: float, noise_w: float, snr_th: float,
        ready_mask:wp.uint32,
    ):
        """UavNetSim Greedy/DSDV packet_reception direct Phy.unicast ACK.

        This transmission does NOT request MAC channel_states[tx], and thus
        can coexist with a main CSMA DATA TX of the SAME source node.
        Source fidelity is deliberate; this is not physical half-duplex.
        """
        if dims.overlap_weighted_sinr_optin != 0:
            for rx in range(dims.n_radio):
                if int(s.rx_lock[e, rx]) >= 0:
                    _flush_rx_interf_v307(s,e,rx,s.now[e])
        ack_index=tx+ack_slot*dims.n_radio
        s.direct_ack_due[e,ack_index] = NEVER_US
        s.direct_ack_end[e,ack_index] = s.now[e]+TX_MAC_ACK_US
        s.direct_ack_power_v392[e,ack_index] = ack_tx_w_v392(s,dims,e,tx,tx_p)
        if dims.route_mode == 2:
            for other_rx in range(dims.n_radio):
                if ack_slot == 0:
                    idx=dims.n_radio+(2*tx+1)*dims.n_radio+other_rx
                else:
                    idx=dims.n_radio+2*dims.n_radio*dims.n_radio+((ack_slot-1)*dims.n_radio+tx)*dims.n_radio+other_rx
                s.rx_interf_energy[e,idx]=0.0
                s.rx_rf_exposure_v383[e,idx]=0.0
        rx = int(s.direct_ack_dst[e,ack_index])
        if dims.route_mode != 2 and rx >= 0 and rx != tx and s.radio_alive[e, rx] != wp.uint8(0):
            p_rx = s.direct_ack_power_v392[e,ack_index] * s.gain[e, tx, rx]
            rx_lock_th = cca_th if dims.rx_lock_on_cca != 0 else noise_w * snr_th
            if (int(s.rx_lock[e, rx]) < 0 and
                int(s.state[e, rx]) != ST_TX and int(s.state[e, rx]) != ST_TX_ACK and
                p_rx >= rx_lock_th):
                s.rx_lock[e, rx] = wp.int8(tx)
                s.rx_lock_direct_ack[e, rx] = wp.uint8(1)
                s.rx_corrupt[e, rx] = wp.uint8(0)
                s.rx_sig[e, rx] = p_rx
                s.rx_interf[e, rx] = _sum_interf_v67(s,dims,e,rx,tx,tx_p)
                if dims.overlap_weighted_sinr_optin != 0:
                    s.rx_lock_dur_us[e, rx] = TX_MAC_ACK_US
                    s.rx_interf_last_us[e, rx] = s.now[e]
                    s.rx_interf_energy[e, rx] = 0.0
                    s.rx_sig_energy[e, rx] = 0.0
        # Source direct PHY ACK has no channel_states request: existing
        # CsmaCa.listen() probes may observe it at THIS timestamp.
        for listener in range(dims.n_radio):
            if listener == tx or s.radio_alive[e,listener] == wp.uint8(0):
                continue
            if (ready_mask & (wp.uint32(1)<<wp.uint32(listener)))!=wp.uint32(0):
                continue
            rst = int(s.state[e,listener])
            if (rst == ST_DIFS or rst == ST_BACKOFF) and _busy_v67(
                s,dims,e,listener,tx_p,cca_th
            ) != 0:
                if dims.route_mode==2:
                    # The source-parity profile has direct PHY ACKs: no MAC
                    # resource grant postpones the existing listener probe.
                    # Keep Neighbor82's audited production ordering unchanged.
                    due=s.now[e] if dims.neighbor82_v377==0 else s.now[e]+1
                    if due<s.source_listen_poll_due[e,listener]:
                        s.source_listen_poll_due[e,listener]=due
                else:
                    if rst == ST_BACKOFF:
                        rem = s.deadline[e,listener] - s.now[e]
                        s.backoff_rem[e,listener] = rem if rem > 0 else 0
                        s.frozen[e,listener] = wp.uint8(1)
                    s.state[e,listener] = wp.int8(ST_IDLE)
                    s.deadline[e,listener] = NEVER_US
        if dims.overlap_weighted_sinr_optin != 0:
            _refresh_interf_v307(s,dims,e,tx_p)

    @wp.func
    def _v316_finish_source_direct_ack(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, tx: int, ack_slot: int,
        noise_w: float, snr_th: float,
    ):
        """Deliver source network-layer ACK when its independent PHY completes."""
        if dims.overlap_weighted_sinr_optin != 0:
            for rx in range(dims.n_radio):
                if int(s.rx_lock[e, rx]) >= 0:
                    _flush_rx_interf_v307(s,e,rx,s.now[e])
        s.tx_airtime[e,tx] += TX_MAC_ACK_US
        if dims.ack_power_control_v392 != 0:
            ai=tx+ack_slot*dims.n_radio
            s.ack_extra_energy_j_v392[e,tx] += (
                s.direct_ack_power_v392[e,ai]-s.tx_power_current[e]
            )*(dims.pa_slope * 1.0e-6)*float(TX_MAC_ACK_US)
        ack_index = tx + ack_slot*dims.n_radio
        s.direct_ack_end[e,ack_index] = NEVER_US
        rx = int(s.direct_ack_dst[e,ack_index])
        if rx >= 0 and (dims.route_mode == 2 or (int(s.rx_lock[e, rx]) == tx and s.rx_lock_direct_ack[e, rx] != wp.uint8(0))):
            sinr = s.rx_sig[e, rx] / (noise_w + s.rx_interf[e, rx])
            if dims.route_mode == 2:
                sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,1+ack_slot,TX_MAC_ACK_US,noise_w)
            elif dims.overlap_weighted_sinr_optin != 0:
                duration = wp.max(1.0, float(s.rx_lock_dur_us[e, rx]))
                sinr = s.rx_sig_energy[e, rx] / (noise_w * duration + s.rx_interf_energy[e, rx])
            ok = ((dims.route_mode == 2 or s.rx_corrupt[e, rx] == wp.uint8(0)) and
                sinr >= snr_th and s.gain[e, tx, rx] > 0.0)
            s.source_direct_ack_last_sinr_db[e,rx] = (
                4.3429448190325175 * wp.log(sinr) if sinr > 0.0 else -200.0
            )
            if ok:
                wp.atomic_add(s.source_direct_ack_phy_ok,e,1)
            else:
                wp.atomic_add(s.source_direct_ack_phy_fail,e,1)
            s.rx_lock[e, rx] = wp.int8(-1)
            s.rx_lock_direct_ack[e, rx] = wp.uint8(0)
            s.rx_corrupt[e, rx] = wp.uint8(0)
            if dims.overlap_weighted_sinr_optin != 0:
                s.rx_lock_dur_us[e,rx] = 0
                s.rx_interf_energy[e,rx] = 0.0
                s.rx_sig_energy[e,rx] = 0.0
                s.rx_interf_inst[e,rx] = 0.0
            ack_match = int(0)
            if dims.decouple_wait_ack != 0:
                if s.wait_ack_deadline[e, rx] != NEVER_US and (
                    int(s.wait_ack_pid[e, rx]) == int(s.direct_ack_pid[e, ack_index])
                ):
                    ack_match = 1
            elif int(s.state[e, rx]) == ST_WAIT_ACK and (
                int(s.tx_pkt_id[e, rx]) == int(s.direct_ack_pid[e, ack_index])
            ):
                ack_match = 1
            if dims.radio_listen_energy != 0 and dims.route_mode != 2 and ok:
                s.rx_decoded_airtime_us[e,rx] += TX_MAC_ACK_US
            if ok and ack_match != 0:
                if dims.decouple_wait_ack != 0:
                    s.wait_ack_deadline[e, rx] = NEVER_US
                    s.wait_ack_pid[e, rx] = -1
                    s.wait_ack_nh[e, rx] = wp.int8(-1)
                    s.frozen[e, rx] = wp.uint8(0)
                    s.backoff_rem[e, rx] = 0
                else:
                    s.state[e, rx] = wp.int8(ST_IDLE)
                    s.deadline[e, rx] = NEVER_US
                s.retries[e, rx] = wp.uint8(0)
                slot = int(s.active_slot[e, rx])
                if slot >= 0:
                    for pos in range(int(s.q_count[e, rx])):
                        if int(s.q_order[e, rx, pos]) == slot:
                            _qpop_pos_v67(s,e,rx,pos)
                            break
                s.active_slot[e, rx] = wp.int16(-1)
                wp.atomic_add(s.stats_mac_ack,e,1)
        s.direct_ack_dst[e,ack_index] = wp.int8(-1)
        s.direct_ack_pid[e,ack_index] = -1
        if dims.overlap_weighted_sinr_optin != 0:
            _refresh_interf_v307(s,dims,e,s.tx_power_current[e])

    @wp.func
    def _v324_enqueue_source_phy_ack(
        s: NetworkBuffersV67, dims: SimDimsV67,
        e: int, receiver: int, transmitter: int, pid: int, channel_id: int,
    ) -> int:
        """Schedule original PHY-only network ACK without consuming its MAC resource.

        Unlike UavNetSim's unbounded SimPy Channel, Warp has up to eight
        independent in-flight ACK frames per radio. Fail CLOSED on overflow,
        leaving every previously admitted frame unchanged.
        """
        maximum = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
        for slot in range(maximum):
            i = receiver + slot*dims.n_radio
            if s.direct_ack_due[e,i] == NEVER_US and s.direct_ack_end[e,i] == NEVER_US:
                s.direct_ack_due[e,i] = s.now[e] + dims.sifs_us
                s.direct_ack_dst[e,i] = wp.int8(transmitter)
                s.direct_ack_pid[e,i] = pid
                channel_index = receiver + (3 if slot == 0 else 4+slot)*dims.n_radio
                s.dsdv_purge_due[e,channel_index] = channel_id
                return slot
        s.overflow[e] = wp.uint8(4)
        return -1

