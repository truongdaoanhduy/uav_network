"""v6.7/v7.1 Parameterized Warp CSMA/CA Discrete-Event Step Kernel."""
from __future__ import annotations

from zhang_xue.gpu.kernels.mac_v67 import (
    _busy_v67,
    _deliver_data_v67,
    _deliver_e2e_ack_v67,
    _handle_hello_v67,
    _promote_pos_v67,
    _qpop_pos_v67,
    _qpush_v67,
    _rand_slot_v67,
    _start_v67,
    _sum_interf_v67,
)
from zhang_xue.gpu.state_v67 import (
    HAS_WARP,
    HELLO_INT_US,
    HELLO_V89_TX_US,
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
    @wp.func
    def _select_routable_slot_v67(
        s: NetworkBuffersV67, e: int, r: int, t_min: int,
    ) -> int:
        """Prune expired packets, prefer PKT_E2E_ACK, and keep unroutable packets (store-carry-forward)."""
        pos = int(0)
        while pos < int(s.q_count[e, r]):
            phys = int(s.q_order[e, r, pos])
            if s.q_expiry[e, r, phys] <= t_min:
                if phys == int(s.active_slot[e, r]):
                    s.active_slot[e, r] = wp.int8(-1)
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
            s.active_slot[e, r] = wp.int8(-1)
            s.retries[e, r] = wp.uint8(0)
            s.frozen[e, r] = wp.uint8(0)
            s.backoff_rem[e, r] = 0
        best_pos = int(-1)
        for p in range(cnt):
            phys = int(s.q_order[e, r, p])
            dst = int(s.q_dst[e, r, phys])
            nh = int(s.route_hop[e, r, dst]) if s.route_expiry[e, r, dst] > t_min else -1
            if nh < 0:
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
    def _arm_idle_v67(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int,
        t: int, tx_p: float, cca_th: float,
    ):
        if s.radio_alive[e, r] == wp.uint8(0) or int(s.state[e, r]) != ST_IDLE:
            return
        retry_owns_slot = int(s.retries[e, r]) > 0 and int(s.active_slot[e, r]) >= 0
        has_work = 0 if retry_owns_slot else (1 if s.hello_pending[e, r] != wp.uint8(0) else 0)
        if has_work == 0 and int(s.q_count[e, r]) > 0:
            if _select_routable_slot_v67(s, e, r, t) >= 0:
                has_work = 1
            elif s.hello_pending[e, r] != wp.uint8(0) and int(s.retries[e, r]) == 0:
                # _select_routable_slot may just have released a stale retry;
                # schedule the pending HELLO needed to rediscover a route.
                has_work = 1
        if has_work != 0 and _busy_v67(s, dims, e, r, tx_p, cca_th) == 0:
            s.state[e, r] = wp.int8(ST_DIFS)
            s.deadline[e, r] = t + dims.difs_us

    @wp.func
    def _frame_airtime_v67(s: NetworkBuffersV67, dims: SimDimsV67, e: int, tx: int) -> int:
        if int(s.state[e, tx]) == ST_TX_ACK:
            return TX_MAC_ACK_US
        slot = int(s.active_slot[e, tx])
        if slot < 0:
            return HELLO_V89_TX_US if dims.enable_peer_telemetry != 0 else 360
        if int(s.q_type[e, tx, slot]) == PKT_E2E_ACK:
            return 360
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
    def _finish_tx_v67(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, tx: int,
        noise_w: float, snr_th: float,
    ):
        st = int(s.state[e, tx])
        s.tx_airtime[e, tx] = s.tx_airtime[e, tx] + _frame_airtime_v67(s, dims, e, tx)
        s.state[e, tx] = wp.int8(ST_IDLE)
        s.deadline[e, tx] = NEVER_US
        if st == ST_TX_ACK:
            nh = int(s.next_hop[e, tx])
            # ACK preambles lock every listener, including radios other than the
            # destination. Every matching lock must end with the physical frame.
            for rx in range(dims.n_radio):
                if int(s.rx_lock[e, rx]) != tx:
                    continue
                sinr = s.rx_sig[e, rx] / (noise_w + s.rx_interf[e, rx])
                ok = (s.rx_corrupt[e, rx] == wp.uint8(0)) and (sinr >= snr_th) and (s.gain[e, tx, rx] > 0.0)
                s.rx_lock[e, rx] = wp.int8(-1)
                s.rx_corrupt[e, rx] = wp.uint8(0)
                if rx == nh and ok and int(s.state[e, rx]) == ST_WAIT_ACK and int(s.tx_pkt_id[e, rx]) == int(s.ack_pid[e, tx]):
                    s.state[e, nh] = wp.int8(ST_IDLE)
                    s.deadline[e, nh] = NEVER_US
                    s.retries[e, nh] = wp.uint8(0)
                    slot = int(s.active_slot[e, nh])
                    if slot >= 0:
                        for pos in range(int(s.q_count[e, nh])):
                            if int(s.q_order[e, nh, pos]) == slot:
                                _qpop_pos_v67(s, e, nh, pos)
                                break
                    s.active_slot[e, nh] = wp.int8(-1)
                    wp.atomic_add(s.stats_mac_ack, e, 1)
            return

        slot = int(s.active_slot[e, tx])
        is_hello = 1 if slot < 0 else 0
        nh = int(s.next_hop[e, tx])
        for rx in range(dims.n_radio):
            if rx == tx or int(s.rx_lock[e, rx]) != tx:
                continue
            sinr = s.rx_sig[e, rx] / (noise_w + s.rx_interf[e, rx])
            ok = (s.rx_corrupt[e, rx] == wp.uint8(0)) and (sinr >= snr_th) and (s.gain[e, tx, rx] > 0.0)
            s.rx_lock[e, rx] = wp.int8(-1)
            s.rx_corrupt[e, rx] = wp.uint8(0)
            if not ok:
                continue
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
            if s.now[e] >= s.q_expiry[e, tx, slot]:
                # Keep historical PHY ACK for an already decoded but expired
                # application frame. This explicitly does NOT imply custody.
                wp.atomic_add(s.stats_ttl, e, 1)
                ack_eligible = 1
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
                    if seen != 0:
                        # Retry after ACK loss: a packet admitted previously
                        # may be ACKed even when the current queue is full.
                        # received_pid only records successful _qpush results.
                        ack_eligible = 1
                    else:
                        ent = int(s.q_entries[e, tx, slot])
                        ns = _qpush_v67(
                            s, dims, e, rx, ptype, s.next_pid[e], src, dst, seq,
                            s.q_expiry[e, tx, slot],
                            (vis | (wp.uint32(1) << wp.uint32(rx))) & dims.node_mask_all,
                            hops, ent,
                        )
                        if ns >= 0:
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
                if rst == ST_IDLE or rst == ST_DIFS or rst == ST_BACKOFF:
                    if rst == ST_BACKOFF:
                        rem = s.deadline[e, rx] - s.now[e]
                        s.backoff_rem[e, rx] = rem if rem > 0 else 0
                        s.frozen[e, rx] = wp.uint8(1)
                    s.ack_dst[e, rx] = wp.int8(tx)
                    s.ack_pid[e, rx] = s.q_pid[e, tx, slot]
                    s.state[e, rx] = wp.int8(ST_SIFS)
                    s.deadline[e, rx] = s.now[e] + dims.sifs_us

        if is_hello == 0:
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
                    rem = s.backoff_rem[e, r] if s.frozen[e, r] != wp.uint8(0) else (_rand_slot_v67(s, dims, e, r, int(s.retries[e, r])) * dims.slot_us)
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
                chosen = _select_routable_slot_v67(s, e, r, t)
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
        ev = int(0)
        completed = int(0)
        for r in range(dims.n_radio):
            # Finish credits the full frame. Subtract the carried prefix
            # already billed in prior windows; add any current prefix left
            # unfinished at the end of this window.
            s.tx_airtime[e, r] -= _carry_airtime_v67(s, dims, e, r)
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
                    prior_ok = s.rx_sig[e, r] >= (noise_w + s.rx_interf[e, r]) * snr_th
                    signal = tx_p * s.gain[e, tx, r]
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
                if s.deadline[e, r] < t_min:
                    t_min = s.deadline[e, r]
            if t_min > end_t:
                completed = 1
                break
            if ev == max_ev:
                break
            s.now[e] = t_min
            ev = ev + 1
            for r in range(dims.n_radio):
                if s.radio_alive[e, r] == wp.uint8(0):
                    continue
                if s.hello_due[e, r] <= t_min:
                    s.hello_pending[e, r] = wp.uint8(1)
                    for d in range(dims.n_radio):
                        if s.route_expiry[e, r, d] <= t_min:
                            s.route_hop[e, r, d] = wp.int8(-1)
                            s.route_dist[e, r, d] = wp.int8(127)
                            s.route_mask[e, r, d] = wp.uint32(0)
                            s.route_expiry[e, r, d] = 0
                        s.hello_dv_hop[e, r, d] = s.route_hop[e, r, d]
                        s.hello_dv_dist[e, r, d] = s.route_dist[e, r, d]
                        s.hello_dv_mask[e, r, d] = s.route_mask[e, r, d]
                    s.hello_due[e, r] = t_min + HELLO_INT_US
                if s.deadline[e, r] == t_min and (int(s.state[e, r]) == ST_TX or int(s.state[e, r]) == ST_TX_ACK):
                    _finish_tx_v67(s, dims, e, r, noise_w, snr_th)
            ready_mask = _prepare_starts_v93(s, dims, e, t_min, tx_p, cca_th)
            for r in range(dims.n_radio):
                if s.radio_alive[e, r] == wp.uint8(0):
                    continue
                st = int(s.state[e, r])
                if st == ST_BACKOFF and s.deadline[e, r] == t_min:
                    if (ready_mask & (wp.uint32(1) << wp.uint32(r))) == wp.uint32(0):
                        s.state[e, r] = wp.int8(ST_IDLE)
                        s.deadline[e, r] = NEVER_US
                    elif s.hello_pending[e, r] != wp.uint8(0) and not (int(s.retries[e, r]) > 0 and int(s.active_slot[e, r]) >= 0):
                        s.hello_pending[e, r] = wp.uint8(0)
                        s.active_slot[e, r] = wp.int8(-1)
                        pid = s.next_pid[e]
                        s.next_pid[e] = pid + 1
                        _start_v67(s, dims, e, r, HELLO_V89_TX_US if dims.enable_peer_telemetry != 0 else 360, -1, 0, pid, tx_p, cca_th, noise_w, snr_th, ready_mask)
                    elif int(s.q_count[e, r]) > 0:
                        phys0 = _select_routable_slot_v67(s, e, r, t_min)
                        if phys0 < 0:
                            s.state[e, r] = wp.int8(ST_IDLE)
                            s.deadline[e, r] = NEVER_US
                        else:
                            dst = int(s.q_dst[e, r, phys0])
                            nh = int(s.route_hop[e, r, dst])
                            s.active_slot[e, r] = wp.int8(phys0)
                            dur = 360 if int(s.q_type[e, r, phys0]) == PKT_E2E_ACK else (dims.data_header_us + 32 * int(s.q_entries[e, r, phys0]))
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
                        s.active_slot[e, r] = wp.int8(-1)
                        s.retries[e, r] = wp.uint8(0)
                        s.frozen[e, r] = wp.uint8(0)
                        s.backoff_rem[e, r] = 0
                    s.state[e, r] = wp.int8(ST_IDLE)
                    s.deadline[e, r] = NEVER_US
                _arm_idle_v67(s, dims, e, r, t_min, tx_p, cca_th)
        if completed == 0:
            s.overflow[e] = wp.uint8(1)
        else:
            s.now[e] = end_t
        for r in range(dims.n_radio):
            s.tx_airtime[e, r] += _carry_airtime_v67(s, dims, e, r)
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
            _step_v67_lane(e, s, dims, dur_us, max_ev, tx_p, cca_th, noise_w, snr_th)
