"""v6.7/v7.1 Parameterized Warp CSMA/CA Discrete-Event Step Kernel."""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.network_view_v411_abort_main_tx_on_blackout_v408 import NV411_abort_main_tx_on_blackout_v408_0,NV411_abort_main_tx_on_blackout_v408_1
    from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
    from zhang_xue.gpu.network_view_v411_select_routable_slot_v67 import NV411_select_routable_slot_v67_0,NV411_select_routable_slot_v67_1
    from zhang_xue.gpu.network_view_v411_source_overlap_energy_v384 import NV411_source_overlap_energy_v384_0,NV411_source_overlap_energy_v384_1,NV411_source_overlap_energy_v384_2
    from zhang_xue.gpu.network_view_v411_handle_ack_timeout_v395 import NV411_handle_ack_timeout_v395_0,NV411_handle_ack_timeout_v395_1,NV411_handle_ack_timeout_v395_2
    from .event_phases_v395 import _handle_ack_timeout_v395
    from .blackout_ack_wait_v399 import suspend_ack_wait_v399,abort_main_tx_on_blackout_v408
    from .mac_storage_v383 import _source_attempts_used_v395
    from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383
    from zhang_xue.gpu.kernels.ack_carry_energy_v392 import apply_ack_carry_energy_v392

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

    # The network simulation is forward-only; learner gradients are PyTorch.
    # Avoid compiling unused Warp adjoints for the large event kernel.
    wp.set_module_options({"enable_backward": False})
    from zhang_xue.gpu.kernels.routing_v312 import (
        _v312_hello_due, _v315_purge_dsdv, _v315_ctrl_pop,
        _v315_snapshot_hello,
    )

    from .event_queue_v383 import (_candidate_owner_pid_v395,_candidate_exponent_v395,_hello_first_v383, _select_routable_slot_v67, _v319_dsdv_poll_waiting_list, _arm_idle_v67, _frame_airtime_v67, _carry_airtime_v67, _v316_direct_ack_airtime_carry, _v316_start_source_direct_ack, _v316_finish_source_direct_ack, _v324_enqueue_source_phy_ack)

    from .event_finish_v383 import _finish_tx_v67
    from .event_phases_v395 import (_barrier1_finish_tx_v395,
        _barrier2_listen_polls_v395,_barrier3_timers_v395,
        _barrier3_ack_timeouts_v395,_barrier5_start_tx_v395,
        _clear_step_accumulators_v395)

    @wp.func(inline=False)
    def _prepare_starts_v93(
        s: wp.ref[NetworkBuffersV67], dims: SimDimsV67, e: int, t: int,
        tx_p: float, cca_th: float,
    ) -> wp.uint32:
        """Two phases: finish every DIFS, then select starts before any TX."""
        for r in range(dims.n_radio):
            if s.radio_alive[e, r] == wp.uint8(0):
                continue
            # No MAC contention RNG, backoff or owner selection in blackout.
            if dims.neighbor82_v377 != 0 and s.radio_in_blackout_v396[e, r] != wp.uint8(0):
                continue
            if int(s.state[e, r]) == ST_DIFS and s.deadline[e, r] == t:
                if _busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state), dims, e, r, tx_p, cca_th) != 0:
                    s.state[e, r] = wp.int8(ST_IDLE)
                    s.deadline[e, r] = NEVER_US
                else:
                    exponent=int(s.retries[e,r])
                    owner_pid=_candidate_owner_pid_v395(s,dims,e,r,t)
                    if s.overflow[e]!=wp.uint8(0):return wp.uint32(0)
                    if owner_pid==0:
                        # D4-08: TTL/route expired while in DIFS. No owner
                        # => no backoff and crucially no RNG consumption.
                        s.state[e,r]=wp.int8(ST_IDLE)
                        s.deadline[e,r]=NEVER_US
                        s.frozen[e,r]=wp.uint8(0)
                        s.backoff_rem[e,r]=0
                        s.backoff_rem[e,r+dims.n_radio]=0
                        continue
                    same_owner=(s.frozen[e,r]!=wp.uint8(0) and
                        s.backoff_rem[e,r+dims.n_radio]==owner_pid)
                    if dims.route_mode==2:
                        exponent=_candidate_exponent_v395(s,dims,e,r,t)
                        if s.overflow[e]!=wp.uint8(0):return wp.uint32(0)
                    if same_owner:
                        rem=s.backoff_rem[e,r]
                    else:
                        rem=_rand_slot_v67(s.rng,dims,e,r,exponent)*dims.slot_us
                        s.backoff_rem[e,r+dims.n_radio]=owner_pid
                    s.backoff_rem[e,r]=rem
                    s.frozen[e, r] = wp.uint8(0)
                    s.state[e, r] = wp.int8(ST_BACKOFF)
                    s.deadline[e, r] = t + rem
        ready = wp.uint32(0)
        for r in range(dims.n_radio):
            if s.radio_alive[e, r] == wp.uint8(0) or s.deadline[e, r] != t:
                continue
            if dims.neighbor82_v377 != 0 and s.radio_in_blackout_v396[e, r] != wp.uint8(0):
                continue
            st = int(s.state[e, r])
            if st == ST_SIFS:
                ready = ready | (wp.uint32(1) << wp.uint32(r))
            elif st == ST_BACKOFF and _busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state), dims, e, r, tx_p, cca_th) == 0:
                # Selection may discard a stale retry/expired route. Re-read ownership
                # afterward so pending HELLO can use the completed backoff.
                chosen = _select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,dsdv_purge_due=s.dsdv_purge_due,frozen=s.frozen,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order),NV411_select_routable_slot_v67_1(q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl), dims, e, r, t)
                retry_owns_slot = int(s.retries[e, r]) > 0 and int(s.active_slot[e, r]) >= 0
                if chosen >= 0 or (s.hello_pending[e, r] != wp.uint8(0) and not retry_owns_slot):
                    ready = ready | (wp.uint32(1) << wp.uint32(r))
        return ready

    @wp.func(inline=False)
    def _step_v67_lane(
        e: int,
        s: wp.ref[NetworkBuffersV67],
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
        if dims.neighbor82_v377!=0:
            # A new constant-channel window may have new gains/blackout/power.
            # The prior window's no-carrier-change proof no longer holds.
            # Resume at the first ORIGINAL polling slot strictly after now;
            # if still busy, barrier2 can coalesce again using current frames.
            for r in range(dims.n_radio):
                idx=r+dims.n_radio
                due=s.source_listen_poll_due[e,idx]
                if (s.radio_alive[e,r]!=wp.uint8(0) and due!=NEVER_US and
                        due>s.now[e]+dims.slot_us):
                    phase=(due-s.now[e])%dims.slot_us
                    wait=phase if phase>0 else dims.slot_us
                    s.source_listen_poll_due[e,idx]=s.now[e]+wait
        # B-05: Xue on-board store-and-forward. For Neighbor82 ONLY, a
        # blackout does not consume the radio DATA packet TTL or pending ACK
        # watermark lifetime. Shift both deadlines by the elapsed simulated
        # blackout duration before source event-expiration is evaluated.
        # This is not applied to frozen source DSDV/SimPy parity mode.
        if dims.neighbor82_v377!=0:
            for r in range(dims.n_radio):
                if s.radio_in_blackout_v396[e,r]==wp.uint8(0):
                    continue
                # D4-10: a completed final TX aborted in ACK-wait counts
                # as a retry when blackout makes ACK reception impossible.
                if (int(s.state[e,r])==ST_WAIT_ACK or
                        s.wait_ack_deadline[e,r]!=NEVER_US):
                    slot=int(s.active_slot[e,r])
                    if slot>=0 and slot<dims.q_cap and s.q_used[e,r,slot]!=wp.uint8(0):
                        _handle_ack_timeout_v395(NV411_handle_ack_timeout_v395_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,frozen=s.frozen,next_hop=s.next_hop,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_order=s.q_order),NV411_handle_ack_timeout_v395_1(q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,state=s.state,stats_drop=s.stats_drop),NV411_handle_ack_timeout_v395_2(stats_retry=s.stats_retry,wait_ack_deadline=s.wait_ack_deadline,wait_ack_nh=s.wait_ack_nh,wait_ack_pid=s.wait_ack_pid),dims,e,r,int(s.now[e]),1)
                        if s.overflow[e]!=wp.uint8(0):return
                suspend_ack_wait_v399(s.active_slot,s.deadline,s.next_hop,s.q_used,s.retries,s.state,s.tx_pkt_id,s.wait_ack_deadline,s.wait_ack_nh,s.wait_ack_pid,dims,e,r)
                s.source_listen_poll_due[e,r]=NEVER_US
                s.source_listen_poll_due[e,r+dims.n_radio]=NEVER_US
                # B-05 / V397: entering blackout aborts unfinished source
                # direct PHY ACK sidecars, including SIFS-pending ACKs.
                # Cancel BEFORE the carry-reversal loop below: the already
                # transmitted prefix was billed in the PREVIOUS tick and
                # must not be subtracted from this tick as negative airtime.
                # An interrupted ACK must never be delivered to the sender;
                # the original DATA remains pending its normal retry path.
                if dims.route_mode==2:
                    for ack_k in range(SOURCE_PHY_ACK_CAP):
                        ack_idx=r+ack_k*dims.n_radio
                        s.direct_ack_due[e,ack_idx]=NEVER_US
                        s.direct_ack_end[e,ack_idx]=NEVER_US
                        s.direct_ack_dst[e,ack_idx]=wp.int8(-1)
                        s.direct_ack_pid[e,ack_idx]=-1
                        s.direct_ack_power_v392[e,ack_idx]=0.0
                # Entry into a radio blackout aborts any ongoing MAIN RF
                # frame BEFORE subtracting its carry from this tick.  Its
                # prefix was already billed last tick, but no new airtime is
                # transmitted after blackout starts. Keep the DATA in FIFO.
                st=int(s.state[e,r])
                if st==ST_TX or st==ST_TX_ACK:
                    for rx in range(dims.n_radio):
                        if int(s.rx_lock[e,rx])==r:
                            s.rx_lock[e,rx]=wp.int8(-1)
                            s.rx_lock_direct_ack[e,rx]=wp.uint8(0)
                            s.rx_corrupt[e,rx]=wp.uint8(0)
                            s.rx_sig[e,rx]=0.0
                            s.rx_interf[e,rx]=0.0
                            s.rx_lock_dur_us[e,rx]=0
                            s.rx_sig_energy[e,rx]=0.0
                            s.rx_interf_energy[e,rx]=0.0
                            s.rx_interf_inst[e,rx]=0.0
                    abort_main_tx_on_blackout_v408(NV411_abort_main_tx_on_blackout_v408_0(ack_dst=s.ack_dst,ack_pid=s.ack_pid,active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,frozen=s.frozen,next_hop=s.next_hop,now=s.now,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,source_attempt_count=s.source_attempt_count),NV411_abort_main_tx_on_blackout_v408_1(source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,state=s.state,tx_pkt_id=s.tx_pkt_id),dims,e,r)
                elif st==ST_DIFS or st==ST_BACKOFF or st==ST_SIFS:
                    if st==ST_SIFS:
                        s.ack_dst[e,r]=wp.int8(-1)
                        s.ack_pid[e,r]=-1
                    # Freeze the remaining backoff for the same owner; never
                    # draw a fresh random slot while the radio is blackout.
                    if st==ST_BACKOFF:
                        left=s.deadline[e,r]-s.now[e]
                        if left>=0:
                            s.backoff_rem[e,r]=left
                        s.frozen[e,r]=wp.uint8(1)
                    s.state[e,r]=wp.int8(ST_IDLE)
                    s.deadline[e,r]=NEVER_US
                for q in range(dims.q_cap):
                    if s.q_used[e,r,q]!=wp.uint8(0):
                        old=s.q_expiry[e,r,q]
                        if (old>s.now[e] and old<NEVER_US-dur_us and
                                (int(s.q_type[e,r,q])==PKT_DATA or
                                 int(s.q_type[e,r,q])==PKT_E2E_ACK)):
                            s.q_expiry[e,r,q]=old+dur_us
                            s.q_expiry[e,r,q+3*dims.q_cap]+=dur_us
                            # Preserve lifetime of the *existing* MAC attempt
                            # record, without resetting count/CW after blackout.
                            if (dims.route_mode==2 and int(s.q_type[e,r,q])==PKT_DATA):
                                org=int(s.q_src[e,r,q]);seq=int(s.q_seq[e,r,q])
                                if org>=0 and org<dims.n_uav and seq>0:
                                    b=_source_attempt_bucket_v318(s.source_attempt_expiry,s.source_attempt_key,e,r,org,seq,s.now[e])
                                    if b>=0 and s.source_attempt_key[e,r,org,b]==seq:
                                        s.source_attempt_expiry[e,r,org,b]=old+dur_us
                if r<dims.n_uav:
                    for p in range(dims.p_cap):
                        if s.pending_valid[e,r,p]!=wp.uint8(0):
                            old=s.pending_expiry[e,r,p]
                            if old>s.now[e] and old<NEVER_US-dur_us:
                                s.pending_expiry[e,r,p]=old+dur_us
        s.tx_power_current[e] = tx_p
        ev = int(0)
        completed = int(0)
        for r in range(dims.n_radio):
            # Finish credits the full frame. Subtract the carried prefix
            # already billed in prior windows; add any current prefix left
            # unfinished at the end of this window.
            carry_us=_carry_airtime_v67(s.active_slot,s.deadline,s.now,s.q_entries,s.q_type,s.radio_alive,s.state,dims,e,r)
            s.tx_airtime[e, r] -= carry_us
            if int(s.state[e,r])==ST_TX and s.next_hop[e,r]>=0:
                active=int(s.active_slot[e,r])
                if active>=0 and int(s.q_type[e,r,active])==PKT_DATA:
                    s.data_tx_airtime_us[e,r] -= carry_us
                    if dims.data_power_control != 0:
                        s.data_extra_energy_j[e,r] -= (s.frame_tx_power[e,r]-tx_p)*(dims.pa_slope * 1.0e-6)*float(carry_us)
            if int(s.state[e,r]) == ST_TX and s.next_hop[e,r] < 0:
                s.hello_tx_airtime_us[e,r] -= carry_us
                if dims.hello_power_control != 0:
                    s.hello_extra_energy_j[e,r] -= (s.frame_tx_power[e,r]-tx_p) * (dims.pa_slope * 1.0e-6) * float(carry_us)
            apply_ack_carry_energy_v392(s.ack_extra_energy_j_v392,s.active_slot,s.direct_ack_end,s.direct_ack_power_v392,s.frame_tx_power,s.next_hop,s.now,s.q_type,s.radio_alive,s.state,dims,e,r,carry_us,tx_p,-1.0)
            if dims.route_mode == 2:
                s.tx_airtime[e,r] -= _v316_direct_ack_airtime_carry(s.direct_ack_end,s.now,s.radio_alive,dims,e,r)
            # Movement can deplete a radio between MAC windows. The event
            # scheduler skips it, so its pending frame cannot release locks.
            tx = int(s.rx_lock[e, r])
            if tx >= 0:
                if s.radio_alive[e, tx] == wp.uint8(0) or s.radio_alive[e, r] == wp.uint8(0):
                    s.rx_lock[e, r] = wp.int8(-1)
                    s.rx_corrupt[e, r] = wp.uint8(0)
                    s.rx_sig[e, r] = 0.0
                    s.rx_interf[e, r] = 0.0
                    s.rx_lock_direct_ack[e, r] = wp.uint8(0)
                else:
                    # A frame can span two constant-channel mission ticks.
                    # Both channel blocks must meet the decode threshold.
                    # Preserve failures from the previous block, then use
                    # current received power and peak interference from this
                    # block only. A corrupt live frame keeps its lock until
                    # it ends; there is no late capture.
                    if dims.overlap_weighted_sinr_optin != 0:
                        _flush_rx_interf_v307(s.rx_interf_energy,s.rx_interf_inst,s.rx_interf_last_us,s.rx_sig,s.rx_sig_energy,e,r,s.now[e])
                        # The receiver integrates desired power too, if gain
                        # changed between mission windows.
                        s.rx_sig[e, r] = _v337_main_tx_w(s.frame_tx_power,s.state,dims,e,tx,tx_p) * s.gain[e, tx, r]
                        s.rx_interf_inst[e, r] = _sum_interf_v67(s.direct_ack_end,s.direct_ack_power_v392,s.dsdv_purge_due,s.frame_tx_power,s.gain,s.now,s.radio_alive,s.rx_lock_direct_ack,s.state,dims,e,r,tx,tx_p)
                    else:
                        prior_ok = s.rx_sig[e, r] >= (noise_w + s.rx_interf[e, r]) * snr_th
                        signal = _v337_main_tx_w(s.frame_tx_power,s.state,dims,e,tx,tx_p) * s.gain[e, tx, r]
                        interf = _sum_interf_v67(s.direct_ack_end,s.direct_ack_power_v392,s.dsdv_purge_due,s.frame_tx_power,s.gain,s.now,s.radio_alive,s.rx_lock_direct_ack,s.state, dims, e, r, tx, tx_p)
                        if not prior_ok or signal <= 0.0 or signal < (noise_w + interf) * snr_th:
                            s.rx_corrupt[e, r] = wp.uint8(1)
                        s.rx_sig[e, r] = signal
                        s.rx_interf[e, r] = interf
            _arm_idle_v67(s, dims, e, r, s.now[e], tx_p, cca_th)
            if s.overflow[e]!=wp.uint8(0):return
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
                _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),dims,e,t_min,tx_p,cca_th)
            s.now[e] = t_min
            ev = ev + 1
            _barrier1_finish_tx_v395(s,dims,e,t_min,noise_w,snr_th)
            if s.overflow[e]!=wp.uint8(0):break
            _barrier2_listen_polls_v395(s,dims,e,t_min,tx_p,cca_th)
            _barrier3_timers_v395(s,dims,e,t_min)
            if s.overflow[e]!=wp.uint8(0):break
            _barrier3_ack_timeouts_v395(s,dims,e,t_min)
            if s.overflow[e]!=wp.uint8(0):break
            ready_mask=_prepare_starts_v93(s,dims,e,t_min,tx_p,cca_th)
            if s.overflow[e]!=wp.uint8(0):break
            _barrier5_start_tx_v395(s,dims,e,t_min,tx_p,cca_th,noise_w,snr_th,ready_mask)
            if s.overflow[e]!=wp.uint8(0):break
            for r in range(dims.n_radio):
                if s.radio_alive[e,r]!=wp.uint8(0):
                    _arm_idle_v67(s,dims,e,r,t_min,tx_p,cca_th)
                    if s.overflow[e]!=wp.uint8(0):break
            if s.overflow[e]!=wp.uint8(0):break
        if completed==0 or s.overflow[e]!=wp.uint8(0):
            if s.overflow[e]==wp.uint8(0):
                s.overflow[e]=wp.uint8(1)
            s.event_count[e]=s.event_count[e]+ev
            return
        else:
            if dims.route_mode == 2:
                _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),dims,e,end_t,tx_p,cca_th)
            s.now[e] = end_t
        for r in range(dims.n_radio):
            carry_us=_carry_airtime_v67(s.active_slot,s.deadline,s.now,s.q_entries,s.q_type,s.radio_alive,s.state,dims,e,r)
            s.tx_airtime[e,r]+=carry_us
            if int(s.state[e,r])==ST_TX and s.next_hop[e,r]>=0:
                active=int(s.active_slot[e,r])
                if active>=0 and int(s.q_type[e,r,active])==PKT_DATA:
                    s.data_tx_airtime_us[e,r] += carry_us
                    if dims.data_power_control != 0:
                        s.data_extra_energy_j[e,r] += (s.frame_tx_power[e,r]-tx_p)*(dims.pa_slope * 1.0e-6)*float(carry_us)
            if int(s.state[e,r]) == ST_TX and s.next_hop[e,r] < 0:
                s.hello_tx_airtime_us[e,r] += carry_us
                if dims.hello_power_control != 0:
                    s.hello_extra_energy_j[e,r] += (s.frame_tx_power[e,r]-tx_p) * (dims.pa_slope * 1.0e-6) * float(carry_us)
            apply_ack_carry_energy_v392(s.ack_extra_energy_j_v392,s.active_slot,s.direct_ack_end,s.direct_ack_power_v392,s.frame_tx_power,s.next_hop,s.now,s.q_type,s.radio_alive,s.state,dims,e,r,carry_us,tx_p,1.0)
            if dims.route_mode == 2:
                s.tx_airtime[e,r] += _v316_direct_ack_airtime_carry(s.direct_ack_end,s.now,s.radio_alive,dims,e,r)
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
            if clear_accumulators!=0:
                _clear_step_accumulators_v395(s.ack_extra_energy_j_v392,s.data_extra_energy_j,s.data_tx_airtime_us,s.hello_extra_energy_j,s.hello_tx_airtime_us,s.radio_listen_energy_j,s.rx_decoded_airtime_us,s.tx_airtime,s.tx_union_airtime_us_v388,dims,e)
            # A mission tick may contain 100 PHY slices. Enforce ONE global
            # event budget, not 100 independent per-slice budgets.
            used = s.event_count[e] - event_budget_start[e]
            if used < 0 or used > max_ev:
                s.overflow[e] = wp.uint8(1)
                return
            _step_v67_lane(e, s, dims, dur_us, max_ev - used,
                           tx_p, cca_th, noise_w, snr_th)
