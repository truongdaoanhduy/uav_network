"""v6.7/v7.1 Parameterized Warp CSMA/CA Discrete-Event Step Kernel."""
from __future__ import annotations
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

if HAS_WARP:
    # The network simulation is forward-only; learner gradients are PyTorch.
    # Avoid compiling unused Warp adjoints for the large event kernel.
    wp.set_module_options({"enable_backward": False})
    from zhang_xue.gpu.kernels.routing_v312 import (
        _v312_hello_due, _v315_purge_dsdv, _v315_ctrl_pop,
        _v315_snapshot_hello,
    )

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
            if (s.q_expiry[e, r, phys] < t_min or
                    (s.q_expiry[e, r, phys] == t_min and
                     (dims.route_mode != 2 or s.q_expiry[e, r, phys + dims.q_cap] == 0))):
                if phys == int(s.active_slot[e, r]):
                    s.active_slot[e, r] = wp.int16(-1)
                    s.retries[e, r] = wp.uint8(0)
                    s.frozen[e, r] = wp.uint8(0)
                    s.backoff_rem[e, r] = 0
                _qpop_pos_v67(s, e, r, pos)
                wp.atomic_add(s.stats_ttl, e, 1)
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
        best_pos = int(-1)
        for p in range(cnt):
            phys = int(s.q_order[e, r, p])
            if dims.route_mode == 2 and s.q_expiry[e,r,phys+dims.q_cap] != 0:
                # Already in source DSDV waiting_list, do NOT start DATA
                # simply because a route becomes available mid-poll cycle.
                continue
            dst = int(s.q_dst[e, r, phys])
            nh = int(s.route_hop[e, r, dst]) if s.route_expiry[e, r, dst] > t_min else -1
            if nh < 0:
                if dims.route_mode == 2:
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
            feed_delay = int(0)
            if (dims.route_mode == 2 and int(s.retries[e, r]) == 0
                    and s.frozen[e,r] == wp.uint8(0)):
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
            p_rx = ack_tx_w_v383(dims,tx_p) * s.gain[e, tx, rx]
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
            rst = int(s.state[e,listener])
            if (rst == ST_DIFS or rst == ST_BACKOFF) and _busy_v67(
                s,dims,e,listener,tx_p,cca_th
            ) != 0:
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
            if dims.radio_listen_energy != 0 and ok:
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

    @wp.func
    def _finish_tx_v67(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, tx: int,
        noise_w: float, snr_th: float,
    ):
        st = int(s.state[e, tx])
        if dims.overlap_weighted_sinr_optin != 0:
            # Include final time slice while tx still actively interferes.
            for rx in range(dims.n_radio):
                if int(s.rx_lock[e, rx]) >= 0:
                    _flush_rx_interf_v307(s,e,rx,s.now[e])
        finished_us=_frame_airtime_v67(s,dims,e,tx)
        s.tx_airtime[e, tx] = s.tx_airtime[e, tx] + finished_us
        if dims.data_power_control != 0 and st == ST_TX and s.next_hop[e,tx] >= 0:
            slot=int(s.active_slot[e,tx])
            if slot>=0 and int(s.q_type[e,tx,slot])==PKT_DATA:
                s.data_tx_airtime_us[e,tx] += finished_us
                s.data_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e])*5.0e-6*float(finished_us)
        if dims.hello_power_control != 0 and st == ST_TX and s.next_hop[e,tx] < 0:
            s.hello_tx_airtime_us[e,tx] += finished_us
            s.hello_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e]) * 5.0e-6 * float(finished_us)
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
                    sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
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
                if dims.radio_listen_energy != 0 and rx == nh and ok:
                    s.rx_decoded_airtime_us[e,rx] += finished_us
                if rx == nh and ok and ack_match != 0:
                    if dims.decouple_wait_ack != 0:
                        s.wait_ack_deadline[e, nh] = NEVER_US
                        s.wait_ack_pid[e, nh] = -1
                        s.wait_ack_nh[e, nh] = wp.int8(-1)
                        s.frozen[e, nh] = wp.uint8(0)
                        s.backoff_rem[e, nh] = 0
                    else:
                        s.state[e, nh] = wp.int8(ST_IDLE)
                        s.deadline[e, nh] = NEVER_US
                    s.retries[e, nh] = wp.uint8(0)
                    slot = int(s.active_slot[e, nh])
                    if slot >= 0:
                        for pos in range(int(s.q_count[e, nh])):
                            if int(s.q_order[e, nh, pos]) == slot:
                                _qpop_pos_v67(s, e, nh, pos)
                                break
                    s.active_slot[e, nh] = wp.int16(-1)
                    wp.atomic_add(s.stats_mac_ack, e, 1)
            if dims.overlap_weighted_sinr_optin != 0:
                _refresh_interf_v307(s,dims,e,s.tx_power_current[e])
            return

        slot = int(s.active_slot[e, tx])
        is_hello = 1 if slot < 0 else 0
        nh = int(s.next_hop[e, tx])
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
                sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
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
            if dims.radio_listen_energy != 0:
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
            if dims.route_mode != 2 and s.now[e] >= s.q_expiry[e, tx, slot]:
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
                    _deliver_e2e_ack_v67(s, dims, e, rx, src, seq)
                ack_eligible = 1
            else:
                hops = int(s.q_hops[e, tx, slot]) + 1
                vis = s.q_visited[e, tx, slot]
                if hops <= dims.max_hops and (vis & (wp.uint32(1) << wp.uint32(rx))) == wp.uint32(0):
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
                        ns = _qpush_v67(
                            s, dims, e, rx, ptype,
                            (s.q_pid[e,tx,slot] if dims.route_mode == 2 and ptype == PKT_DATA else s.next_pid[e]),
                            src, dst, seq,
                            s.q_expiry[e, tx, slot],
                            (vis | (wp.uint32(1) << wp.uint32(rx))) & dims.node_mask_all,
                            hops, ent,
                        )
                        if ns >= 0:
                            s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]
                            if dims.route_mode != 0 and ptype == PKT_DATA:
                                s.q_upstream_ttl[e, rx, ns] = s.q_upstream_ttl[e, tx, slot]
                            s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]
                            s.next_pid[e] = s.next_pid[e] + 1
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
                        s, dims, e, rx, tx, int(s.q_pid[e,tx,slot]),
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
            _refresh_interf_v307(s,dims,e,s.tx_power_current[e])
        if is_hello == 0:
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

    @wp.func
    def _prepare_starts_v93(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, t: int,
        tx_p: float, cca_th: float,
    ) -> wp.uint32:
        """Two phases: finish every DIFS, then select starts before any TX."""
        for r in range(dims.n_radio):
            if s.radio_alive[e, r] == wp.uint8(0):
                continue
            if int(s.state[e, r]) == ST_DIFS and s.deadline[e, r] == t:
                if _busy_v67(s, dims, e, r, tx_p, cca_th) != 0:
                    s.state[e, r] = wp.int8(ST_IDLE)
                    s.deadline[e, r] = NEVER_US
                else:
                    exponent = int(s.retries[e,r])
                    if dims.route_mode == 2:
                        # Original shared per-packet per-radio attempt counter
                        # persists across shallow-copied relay duplicate DATA.
                        phys = _select_routable_slot_v67(s,dims,e,r,t)
                        if phys >= 0 and int(s.q_type[e,r,phys]) == PKT_DATA:
                            org = int(s.q_src[e,r,phys])
                            seq = int(s.q_seq[e,r,phys])
                            if 0 <= org and org < dims.n_uav and seq > 0:
                                bucket = _source_attempt_bucket_v318(s, e, r, org, seq, t)
                                if bucket < 0:
                                    # All 512 slots genuinely live (not a modulo
                                    # collision). Report unsupported occupancy.
                                    s.overflow[e] = wp.uint8(1)
                                elif s.source_attempt_key[e,r,org,bucket] == seq and s.source_attempt_expiry[e,r,org,bucket] > t:
                                    exponent = wp.max(exponent,int(s.source_attempt_count[e,r,org,bucket]))
                    rem = s.backoff_rem[e, r] if s.frozen[e, r] != wp.uint8(0) else (_rand_slot_v67(s, dims, e, r, exponent) * dims.slot_us)
                    s.frozen[e, r] = wp.uint8(0)
                    s.state[e, r] = wp.int8(ST_BACKOFF)
                    s.deadline[e, r] = t + rem
        ready = wp.uint32(0)
        for r in range(dims.n_radio):
            if s.radio_alive[e, r] == wp.uint8(0) or s.deadline[e, r] != t:
                continue
            st = int(s.state[e, r])
            if st == ST_SIFS:
                ready = ready | (wp.uint32(1) << wp.uint32(r))
            elif st == ST_BACKOFF and _busy_v67(s, dims, e, r, tx_p, cca_th) == 0:
                # Selection may discard a stale retry/expired route. Re-read ownership
                # afterward so pending HELLO can use the completed backoff.
                chosen = _select_routable_slot_v67(s, dims, e, r, t)
                retry_owns_slot = int(s.retries[e, r]) > 0 and int(s.active_slot[e, r]) >= 0
                if chosen >= 0 or (s.hello_pending[e, r] != wp.uint8(0) and not retry_owns_slot):
                    ready = ready | (wp.uint32(1) << wp.uint32(r))
        return ready

    @wp.func
    def _step_v67_lane(
        e: int,
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        dur_us: int,
        max_ev: int,
        tx_p: float,
        cca_th: float,
        noise_w: float,
        snr_th: float,
    ):
        # Invalid transitions remain unusable until reset, including graph/capture
        # callers that deliberately disable synchronous host guard reads.
        if s.overflow[e] != wp.uint8(0):
            return
        if s.now[e] < 0 or s.now[e] >= NEVER_US - dur_us:
            s.overflow[e] = wp.uint8(1)
            return
        end_t = s.now[e] + dur_us
        s.tx_power_current[e] = tx_p
        ev = int(0)
        completed = int(0)
        for r in range(dims.n_radio):
            # Finish credits the full frame. Subtract the carried prefix
            # already billed in prior windows; add any current prefix left
            # unfinished at the end of this window.
            carry_us=_carry_airtime_v67(s,dims,e,r)
            s.tx_airtime[e, r] -= carry_us
            if dims.data_power_control != 0 and int(s.state[e,r])==ST_TX and s.next_hop[e,r]>=0:
                slot=int(s.active_slot[e,r])
                if slot>=0 and int(s.q_type[e,r,slot])==PKT_DATA:
                    s.data_tx_airtime_us[e,r] -= carry_us
                    s.data_extra_energy_j[e,r] -= (s.frame_tx_power[e,r]-tx_p)*5.0e-6*float(carry_us)
            if dims.hello_power_control != 0 and int(s.state[e,r]) == ST_TX and s.next_hop[e,r] < 0:
                s.hello_tx_airtime_us[e,r] -= carry_us
                s.hello_extra_energy_j[e,r] -= (s.frame_tx_power[e,r]-tx_p) * 5.0e-6 * float(carry_us)
            if dims.route_mode == 2:
                s.tx_airtime[e,r] -= _v316_direct_ack_airtime_carry(s,dims,e,r)
            # Movement can deplete a radio between MAC windows. The event
            # scheduler skips it, so its pending frame cannot release locks.
            tx = int(s.rx_lock[e, r])
            if tx >= 0:
                if s.radio_alive[e, tx] == wp.uint8(0) or s.radio_alive[e, r] == wp.uint8(0):
                    s.rx_lock[e, r] = wp.int8(-1)
                    s.rx_corrupt[e, r] = wp.uint8(0)
                    s.rx_sig[e, r] = 0.0
                    s.rx_interf[e, r] = 0.0
                else:
                    # A frame can span two constant-channel mission ticks.
                    # Both channel blocks must meet the decode threshold.
                    # Preserve failures from the previous block, then use
                    # current received power and peak interference from this
                    # block only. A corrupt live frame keeps its lock until
                    # it ends; there is no late capture.
                    if dims.overlap_weighted_sinr_optin != 0:
                        _flush_rx_interf_v307(s,e,r,s.now[e])
                        # The receiver integrates desired power too, if gain
                        # changed between mission windows.
                        s.rx_sig[e, r] = _v337_main_tx_w(s,dims,e,tx,tx_p) * s.gain[e, tx, r]
                        s.rx_interf_inst[e, r] = _sum_interf_v67(s,dims,e,r,tx,tx_p)
                    else:
                        prior_ok = s.rx_sig[e, r] >= (noise_w + s.rx_interf[e, r]) * snr_th
                        signal = _v337_main_tx_w(s,dims,e,tx,tx_p) * s.gain[e, tx, r]
                        interf = _sum_interf_v67(s, dims, e, r, tx, tx_p)
                        if not prior_ok or signal <= 0.0 or signal < (noise_w + interf) * snr_th:
                            s.rx_corrupt[e, r] = wp.uint8(1)
                        s.rx_sig[e, r] = signal
                        s.rx_interf[e, r] = interf
            _arm_idle_v67(s, dims, e, r, s.now[e], tx_p, cca_th)
        while ev <= max_ev:
            t_min = end_t + 1
            for r in range(dims.n_radio):
                if s.radio_alive[e, r] == wp.uint8(0):
                    continue
                if s.hello_due[e, r] < t_min:
                    t_min = s.hello_due[e, r]
                if dims.route_mode == 2:
                    if s.source_listen_poll_due[e,r + dims.n_radio] < t_min:
                        t_min = s.source_listen_poll_due[e,r + dims.n_radio]
                    if s.source_listen_poll_due[e,r] < t_min:
                        t_min = s.source_listen_poll_due[e,r]
                    for ack_k in range(SOURCE_PHY_ACK_CAP):
                        ack_index = r + ack_k*dims.n_radio
                        if s.direct_ack_due[e,ack_index] < t_min:
                            t_min=s.direct_ack_due[e,ack_index]
                        if s.direct_ack_end[e,ack_index] < t_min:
                            t_min=s.direct_ack_end[e,ack_index]
                if dims.route_mode == 2 and s.dsdv_purge_due[e, r] < t_min:
                    t_min = s.dsdv_purge_due[e, r]
                if dims.route_mode == 2 and s.dsdv_purge_due[e, r + dims.n_radio] < t_min:
                    t_min = s.dsdv_purge_due[e, r + dims.n_radio]
                if s.deadline[e, r] < t_min:
                    t_min = s.deadline[e, r]
                if dims.decouple_wait_ack != 0 and s.wait_ack_deadline[e, r] < t_min:
                    t_min = s.wait_ack_deadline[e, r]
            if t_min > end_t:
                completed = 1
                break
            if ev == max_ev:
                break
            if dims.route_mode == 2:
                # Integrate all ongoing main and PHY sidecar frames up to the
                # event instant BEFORE any TX/ACK begins/ends at that timestamp.
                _source_overlap_energy_v319(s,dims,e,t_min,tx_p)
            s.now[e] = t_min
            ev = ev + 1
            for r in range(dims.n_radio):
                if s.radio_alive[e, r] == wp.uint8(0):
                    continue
                # Original DSDV purge runs at 0.5s independent from
                # periodic HELLO (0.5s + routing jitter). Do NOT alias them.
                if dims.route_mode == 2 and s.source_listen_poll_due[e,r + dims.n_radio] == t_min:
                    if _busy_v67(s,dims,e,r,tx_p,cca_th) != 0:
                        s.source_listen_poll_due[e,r + dims.n_radio] = t_min + dims.slot_us
                    else:
                        s.source_listen_poll_due[e,r + dims.n_radio] = NEVER_US
                if dims.route_mode == 2 and s.source_listen_poll_due[e,r] == t_min:
                    s.source_listen_poll_due[e,r] = NEVER_US
                    st_poll = int(s.state[e,r])
                    if (st_poll == ST_DIFS or st_poll == ST_BACKOFF) and (
                        _busy_v67(s,dims,e,r,tx_p,cca_th) != 0
                    ):
                        if st_poll == ST_BACKOFF:
                            rem = s.deadline[e,r] - t_min
                            s.backoff_rem[e,r] = rem if rem > 0 else 0
                            s.frozen[e,r] = wp.uint8(1)
                        s.state[e,r] = wp.int8(ST_IDLE)
                        s.deadline[e,r] = NEVER_US
                        if s.source_listen_poll_due[e,r + dims.n_radio] == NEVER_US:
                            s.source_listen_poll_due[e,r + dims.n_radio] = t_min + dims.slot_us
                if dims.route_mode == 2 and s.dsdv_purge_due[e, r] <= t_min:
                    _v315_purge_dsdv(s, dims, e, r, t_min)
                    s.dsdv_purge_due[e, r] = t_min + DSDV_PURGE_US
                if dims.route_mode == 2 and s.dsdv_purge_due[e, r + dims.n_radio] <= t_min:
                    _v319_dsdv_poll_waiting_list(s,dims,e,r,t_min)
                    s.dsdv_purge_due[e, r + dims.n_radio] = t_min + DSDV_WAITING_POLL_US
                if s.hello_due[e, r] <= t_min:
                    if dims.route_mode == 2:
                        # For V377 the same FIFO emits 82B HELLO but NO DV
                        # advertisement, trigger flood, or multihop routes.
                        # _v312_hello_due creates a real pending FIFO entry
                        # and accounts one generated source HELLO packet.
                        _v312_hello_due(s, dims, e, r, t_min)
                    else:
                        if dims.route_mode != 0:
                            wp.atomic_add(s.stats_control_generated_v312, e, 1)
                            _v312_hello_due(s, dims, e, r, t_min)
                        s.hello_pending[e, r] = wp.uint8(1)
                    if dims.neighbor82_v377 == 0:
                        # V377 has no advertised DV; do not populate any
                        # hidden route-table snapshot in the 82B HELLO.
                        for d in range(dims.n_radio):
                            if dims.route_mode == 0 and s.route_expiry[e, r, d] <= t_min:
                                s.route_hop[e, r, d] = wp.int8(-1)
                                s.route_dist[e, r, d] = wp.int8(127)
                                s.route_mask[e, r, d] = wp.uint32(0)
                                s.route_expiry[e, r, d] = 0
                            s.hello_dv_hop[e, r, d] = s.route_hop[e, r, d]
                            s.hello_dv_dist[e, r, d] = s.route_dist[e, r, d]
                            s.hello_dv_mask[e, r, d] = s.route_mask[e, r, d]
                    if dims.upstream_hello_jitter != 0:
                        # Upstream Greedy/DSDV: random.randint(1000, 2000) us each HELLO.
                        # Independent Warp RNG: same range, not Python Mersenne-Twister sequence.
                        next_rng = mac_next_state_v251(s.hello_rng[e, r])
                        s.hello_rng[e, r] = next_rng
                        jitter_us = HELLO_JITTER_MIN_US + int(
                            mac_draw_v251(next_rng) % wp.uint32(HELLO_JITTER_MAX_US - HELLO_JITTER_MIN_US + 1)
                        )
                        s.hello_due[e, r] = t_min + HELLO_INT_US + jitter_us
                    else:
                        s.hello_due[e, r] = t_min + HELLO_INT_US
                if s.deadline[e, r] == t_min and (int(s.state[e, r]) == ST_TX or int(s.state[e, r]) == ST_TX_ACK):
                    _finish_tx_v67(s, dims, e, r, noise_w, snr_th)
                if dims.route_mode == 2:
                    # Source: each direct Phy.unicast ACK is a separate Channel
                    # frame, even with several overlapping ACKs from one node.
                    for ack_k in range(SOURCE_PHY_ACK_CAP):
                        ack_index=r+ack_k*dims.n_radio
                        if s.direct_ack_end[e,ack_index] == t_min:
                            _v316_finish_source_direct_ack(s,dims,e,r,ack_k,noise_w,snr_th)
                        if s.direct_ack_due[e,ack_index] == t_min:
                            _v316_start_source_direct_ack(s,dims,e,r,ack_k,tx_p,cca_th,noise_w,snr_th)
            ready_mask = _prepare_starts_v93(s, dims, e, t_min, tx_p, cca_th)
            for r in range(dims.n_radio):
                if s.radio_alive[e, r] == wp.uint8(0):
                    continue
                st = int(s.state[e, r])
                if st == ST_BACKOFF and s.deadline[e, r] == t_min:
                    if (ready_mask & (wp.uint32(1) << wp.uint32(r))) == wp.uint32(0):
                        s.state[e, r] = wp.int8(ST_IDLE)
                        s.deadline[e, r] = NEVER_US
                    else:
                        # Source Drone.feed_packet() consumes one mixed FIFO.
                        # Preserve enqueue order across DATA and DSDV HELLO;
                        # a MAC retransmit remains attached to its active frame.
                        phys0 = _select_routable_slot_v67(s, dims, e, r, t_min) if int(s.q_count[e, r]) > 0 else -1
                        retry_owns = int(s.retries[e, r]) > 0 and int(s.active_slot[e, r]) >= 0
                        ctrl_head = int(s.dsdv_ctrl_head[e, r])
                        hello_first = s.hello_pending[e, r] != wp.uint8(0) and (
                            dims.route_mode != 2 or (
                                not retry_owns and (phys0 < 0 or (
                                    s.dsdv_ctrl_arrival[e, r, ctrl_head] <
                                    s.q_arrival[e, r, phys0]
                                ))
                            )
                        )
                        if hello_first:
                            s.active_slot[e, r] = wp.int16(-1)
                            pid = int(0)
                            if dims.route_mode == 2:
                                head = int(s.dsdv_ctrl_head[e,r])
                                s.dsdv_purge_due[e,r + 2*dims.n_radio] = s.dsdv_ctrl_ids[e,r,head + DSDV_CTRL_CAP]
                                if dims.neighbor82_v377 != 0:
                                    s.hello_dv_seq[e,r,r]=s.dsdv_ctrl_ids[e,r,head+2*DSDV_CTRL_CAP]
                                token = _v315_ctrl_pop(s, e, r)
                                pid = wp.abs(token)
                                s.dsdv_active_trigger_id[e, r] = token if token > 0 else 0
                                # Source HelloPacket references the sender's route
                                # table; snapshot at TX rather than packet generation.
                                _v315_snapshot_hello(s, dims, e, r)
                            else:
                                s.hello_pending[e, r] = wp.uint8(0)
                                pid = s.next_pid[e]
                                s.next_pid[e] = pid + 1
                            _start_v67(s, dims, e, r, NEIGHBOR82_TX_US if dims.neighbor82_v377 != 0 else (HELLO_V89_TX_US if dims.enable_peer_telemetry != 0 else UPSTREAM_HELLO_US), -1, 0, pid, tx_p, cca_th, noise_w, snr_th, ready_mask)
                        elif phys0 >= 0:
                            dst = int(s.q_dst[e, r, phys0])
                            nh = int(s.route_hop[e, r, dst])
                            s.active_slot[e, r] = wp.int16(phys0)
                            dur = E2E_ACK_FRAME_US if int(s.q_type[e, r, phys0]) == PKT_E2E_ACK else (dims.data_header_us + 32 * int(s.q_entries[e, r, phys0]))
                            _start_v67(s, dims, e, r, dur, nh, 0, int(s.q_pid[e, r, phys0]), tx_p, cca_th, noise_w, snr_th, ready_mask)
                        else:
                            s.state[e, r] = wp.int8(ST_IDLE)
                            s.deadline[e, r] = NEVER_US
                elif st == ST_SIFS and s.deadline[e, r] == t_min:
                    _start_v67(s, dims, e, r, TX_MAC_ACK_US, int(s.ack_dst[e, r]), 1, int(s.ack_pid[e, r]), tx_p, cca_th, noise_w, snr_th, ready_mask)
                elif st == ST_WAIT_ACK and s.deadline[e, r] == t_min:
                    ret = int(s.retries[e, r]) + 1
                    s.retries[e, r] = wp.uint8(ret)
                    wp.atomic_add(s.stats_retry, e, 1)
                    if ret >= dims.max_retx:
                        wp.atomic_add(s.stats_drop, e, 1)
                        # Source UavNetSim DSDV/Greedy.penalize() is a no-op.
                        # Preserve historical route penalty ONLY in legacy mode.
                        bad_nh = int(-1)
                        if dims.route_mode == 0:
                            bad_nh = int(s.next_hop[e, r])
                        if bad_nh >= 0:
                            for d in range(dims.n_radio):
                                if int(s.route_hop[e, r, d]) == bad_nh:
                                    s.route_hop[e, r, d] = wp.int8(-1)
                                    s.route_dist[e, r, d] = wp.int8(127)
                                    s.route_mask[e, r, d] = wp.uint32(0)
                                    s.route_expiry[e, r, d] = 0
                        slot = int(s.active_slot[e, r])
                        for pos in range(int(s.q_count[e, r])):
                            if int(s.q_order[e, r, pos]) == slot:
                                _qpop_pos_v67(s, e, r, pos)
                                break
                        s.active_slot[e, r] = wp.int16(-1)
                        s.retries[e, r] = wp.uint8(0)
                        s.frozen[e, r] = wp.uint8(0)
                        s.backoff_rem[e, r] = 0
                    s.state[e, r] = wp.int8(ST_IDLE)
                    s.deadline[e, r] = NEVER_US
                # Independent MAC wait timer must not preempt a currently sent ACK:
                # state/deadline may be ST_TX_ACK (for another sender) here.
                if dims.decouple_wait_ack != 0 and s.wait_ack_deadline[e, r] == t_min:
                    ret = int(s.retries[e, r]) + 1
                    s.retries[e, r] = wp.uint8(ret)
                    wp.atomic_add(s.stats_retry, e, 1)
                    if ret >= dims.max_retx:
                        wp.atomic_add(s.stats_drop, e, 1)
                        # Source UavNetSim DSDV/Greedy.penalize() is a no-op.
                        # Preserve historical route penalty ONLY in legacy mode.
                        bad_nh = int(-1)
                        if dims.route_mode == 0:
                            bad_nh = int(s.wait_ack_nh[e, r])
                        if bad_nh >= 0:
                            for d in range(dims.n_radio):
                                if int(s.route_hop[e, r, d]) == bad_nh:
                                    s.route_hop[e, r, d] = wp.int8(-1)
                                    s.route_dist[e, r, d] = wp.int8(127)
                                    s.route_mask[e, r, d] = wp.uint32(0)
                                    s.route_expiry[e, r, d] = 0
                        slot = int(s.active_slot[e, r])
                        for pos in range(int(s.q_count[e, r])):
                            if int(s.q_order[e, r, pos]) == slot:
                                _qpop_pos_v67(s, e, r, pos)
                                break
                        s.active_slot[e, r] = wp.int16(-1)
                        s.retries[e, r] = wp.uint8(0)
                        s.frozen[e, r] = wp.uint8(0)
                        s.backoff_rem[e, r] = 0
                    s.wait_ack_deadline[e, r] = NEVER_US
                    s.wait_ack_pid[e, r] = -1
                    s.wait_ack_nh[e, r] = wp.int8(-1)
                _arm_idle_v67(s, dims, e, r, t_min, tx_p, cca_th)
        if completed == 0:
            s.overflow[e] = wp.uint8(1)
        else:
            if dims.route_mode == 2:
                _source_overlap_energy_v319(s,dims,e,end_t,tx_p)
            s.now[e] = end_t
        for r in range(dims.n_radio):
            carry_us=_carry_airtime_v67(s,dims,e,r)
            s.tx_airtime[e,r]+=carry_us
            if dims.data_power_control != 0 and int(s.state[e,r])==ST_TX and s.next_hop[e,r]>=0:
                slot=int(s.active_slot[e,r])
                if slot>=0 and int(s.q_type[e,r,slot])==PKT_DATA:
                    s.data_tx_airtime_us[e,r] += carry_us
                    s.data_extra_energy_j[e,r] += (s.frame_tx_power[e,r]-tx_p)*5.0e-6*float(carry_us)
            if dims.hello_power_control != 0 and int(s.state[e,r]) == ST_TX and s.next_hop[e,r] < 0:
                s.hello_tx_airtime_us[e,r] += carry_us
                s.hello_extra_energy_j[e,r] += (s.frame_tx_power[e,r]-tx_p) * 5.0e-6 * float(carry_us)
            if dims.route_mode == 2:
                s.tx_airtime[e,r] += _v316_direct_ack_airtime_carry(s,dims,e,r)
        s.event_count[e] = s.event_count[e] + ev

    @wp.kernel
    def step_v67(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        dur_us: int,
        max_ev: int,
        tx_p: float,
        cca_th: float,
        noise_w: float,
        snr_th: float,
    ):
        e = wp.tid()
        _step_v67_lane(e, s, dims, dur_us, max_ev, tx_p, cca_th, noise_w, snr_th)

    @wp.kernel
    def step_v67_unfailed(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        dur_us: int,
        max_ev: int,
        tx_p: float,
        cca_th: float,
        noise_w: float,
        snr_th: float,
        failed: wp.array(dtype=wp.uint8),
    ):
        e = wp.tid()
        if failed[e] == wp.uint8(0):
            for r in range(dims.n_radio):
                s.tx_airtime[e, r] = 0
                s.hello_extra_energy_j[e, r] = 0.0
                s.hello_tx_airtime_us[e,r] = 0
                s.data_extra_energy_j[e,r] = 0.0
                s.data_tx_airtime_us[e,r] = 0
                s.rx_decoded_airtime_us[e,r] = 0
                s.radio_listen_energy_j[e,r] = 0.0
            _step_v67_lane(e, s, dims, dur_us, max_ev, tx_p, cca_th, noise_w, snr_th)
