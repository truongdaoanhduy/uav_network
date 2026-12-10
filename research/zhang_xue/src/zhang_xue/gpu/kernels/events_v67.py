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
    _source_overlap_energy_v384,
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

    from .event_queue_v383 import (_hello_first_v383, _select_routable_slot_v67, _v319_dsdv_poll_waiting_list, _arm_idle_v67, _frame_airtime_v67, _carry_airtime_v67, _v316_direct_ack_airtime_carry, _v316_start_source_direct_ack, _v316_finish_source_direct_ack, _v324_enqueue_source_phy_ack)

    from .event_finish_v383 import _finish_tx_v67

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
                        hello_first=_hello_first_v383(s,dims,e,r,phys)
                        exponent=int(s.retries[e,r]) if phys>=0 and phys==int(s.active_slot[e,r]) else 0
                        if hello_first!=0:
                            exponent=0
                        if hello_first==0 and phys >= 0 and int(s.q_type[e,r,phys]) == PKT_DATA:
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
            if int(s.state[e,r])==ST_TX and s.next_hop[e,r]>=0:
                active=int(s.active_slot[e,r])
                if active>=0 and int(s.q_type[e,r,active])==PKT_DATA:
                    s.data_tx_airtime_us[e,r] -= carry_us
                    if dims.data_power_control != 0:
                        s.data_extra_energy_j[e,r] -= (s.frame_tx_power[e,r]-tx_p)*5.0e-6*float(carry_us)
            if int(s.state[e,r]) == ST_TX and s.next_hop[e,r] < 0:
                s.hello_tx_airtime_us[e,r] -= carry_us
                if dims.hello_power_control != 0:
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
                _source_overlap_energy_v384(s,dims,e,t_min,tx_p,cca_th)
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
                        hello_first = _hello_first_v383(s,dims,e,r,phys0) != 0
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
                _source_overlap_energy_v384(s,dims,e,end_t,tx_p,cca_th)
            s.now[e] = end_t
        for r in range(dims.n_radio):
            carry_us=_carry_airtime_v67(s,dims,e,r)
            s.tx_airtime[e,r]+=carry_us
            if int(s.state[e,r])==ST_TX and s.next_hop[e,r]>=0:
                active=int(s.active_slot[e,r])
                if active>=0 and int(s.q_type[e,r,active])==PKT_DATA:
                    s.data_tx_airtime_us[e,r] += carry_us
                    if dims.data_power_control != 0:
                        s.data_extra_energy_j[e,r] += (s.frame_tx_power[e,r]-tx_p)*5.0e-6*float(carry_us)
            if int(s.state[e,r]) == ST_TX and s.next_hop[e,r] < 0:
                s.hello_tx_airtime_us[e,r] += carry_us
                if dims.hello_power_control != 0:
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
        clear_accumulators: int,
        event_budget_start: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if failed[e] == wp.uint8(0):
            if clear_accumulators != 0:
                for r in range(dims.n_radio):
                    s.tx_airtime[e, r] = 0
                    s.hello_extra_energy_j[e, r] = 0.0
                    s.hello_tx_airtime_us[e,r] = 0
                    s.data_extra_energy_j[e,r] = 0.0
                    s.data_tx_airtime_us[e,r] = 0
                    s.rx_decoded_airtime_us[e,r] = 0
                    s.tx_union_airtime_us_v388[e,r] = 0
                    s.radio_listen_energy_j[e,r] = 0.0
            # A mission tick may contain 100 PHY slices. Enforce ONE global
            # event budget, not 100 independent per-slice budgets.
            used = s.event_count[e] - event_budget_start[e]
            if used < 0 or used > max_ev:
                s.overflow[e] = wp.uint8(1)
                return
            _step_v67_lane(e, s, dims, dur_us, max_ev - used,
                           tx_p, cca_th, noise_w, snr_th)
