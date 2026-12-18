"""Isolated V422 no-route backoff policy; V420/V421 ancestry stays unchanged."""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.network_view_v418_step_v67_lane import NV418_step_v67_lane_0,NV418_step_v67_lane_1,NV418_step_v67_lane_2,NV418_step_v67_lane_3,NV418_step_v67_lane_4,NV418_step_v67_lane_5,NV418_step_v67_lane_6,NV418_step_v67_lane_7,NV418_step_v67_lane_8
    from zhang_xue.gpu.network_view_v418_barrier1_finish_tx_v395 import NV418_barrier1_finish_tx_v395_0,NV418_barrier1_finish_tx_v395_1,NV418_barrier1_finish_tx_v395_2,NV418_barrier1_finish_tx_v395_3,NV418_barrier1_finish_tx_v395_4,NV418_barrier1_finish_tx_v395_5,NV418_barrier1_finish_tx_v395_6,NV418_barrier1_finish_tx_v395_7,NV418_barrier1_finish_tx_v395_8
    from zhang_xue.gpu.network_view_v418_barrier5_start_tx_v395 import NV418_barrier5_start_tx_v395_0,NV418_barrier5_start_tx_v395_1,NV418_barrier5_start_tx_v395_2,NV418_barrier5_start_tx_v395_3,NV418_barrier5_start_tx_v395_4
    from zhang_xue.gpu.network_view_v418_prepare_starts_v93 import NV418_prepare_starts_v93_0,NV418_prepare_starts_v93_1,NV418_prepare_starts_v93_2
    from zhang_xue.gpu.network_view_v418_arm_idle_v67 import NV418_arm_idle_v67_0,NV418_arm_idle_v67_1,NV418_arm_idle_v67_2
    from zhang_xue.gpu.network_view_v418_candidate_exponent_v395 import NV418_candidate_exponent_v395_0,NV418_candidate_exponent_v395_1
    from zhang_xue.gpu.network_view_v418_candidate_owner_pid_v395 import NV418_candidate_owner_pid_v395_0,NV418_candidate_owner_pid_v395_1
    from zhang_xue.gpu.network_view_v418_barrier3_ack_timeouts_v395 import NV418_barrier3_ack_timeouts_v395_0,NV418_barrier3_ack_timeouts_v395_1
    from zhang_xue.gpu.network_view_v418_barrier3_timers_v395 import NV418_barrier3_timers_v395_0,NV418_barrier3_timers_v395_1,NV418_barrier3_timers_v395_2
    from zhang_xue.gpu.network_view_v418_barrier2_listen_polls_v395 import NV418_barrier2_listen_polls_v395_0,NV418_barrier2_listen_polls_v395_1
    from zhang_xue.gpu.network_view_v411_abort_main_tx_on_blackout_v408 import NV411_abort_main_tx_on_blackout_v408_0,NV411_abort_main_tx_on_blackout_v408_1
    from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
    from zhang_xue.gpu.network_view_v411_select_routable_slot_v67 import NV411_select_routable_slot_v67_0,NV411_select_routable_slot_v67_1
    from zhang_xue.gpu.network_view_v411_source_overlap_energy_v384 import NV411_source_overlap_energy_v384_0,NV411_source_overlap_energy_v384_1,NV411_source_overlap_energy_v384_2
    from zhang_xue.gpu.network_view_v411_handle_ack_timeout_v395 import NV411_handle_ack_timeout_v395_0,NV411_handle_ack_timeout_v395_1,NV411_handle_ack_timeout_v395_2
    from zhang_xue.gpu.kernels.event_phases_v395 import _handle_ack_timeout_v395
    from zhang_xue.gpu.kernels.blackout_ack_wait_v399 import suspend_ack_wait_v399,abort_main_tx_on_blackout_v408
    from zhang_xue.gpu.kernels.mac_storage_v383 import _source_attempts_used_v395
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

    from zhang_xue.gpu.kernels.event_queue_v383 import (_candidate_owner_pid_v395,_candidate_exponent_v395,_hello_first_v383, _select_routable_slot_v67, _v319_dsdv_poll_waiting_list, _arm_idle_v67, _frame_airtime_v67, _carry_airtime_v67, _v316_direct_ack_airtime_carry, _v316_start_source_direct_ack, _v316_finish_source_direct_ack, _v324_enqueue_source_phy_ack)

    from zhang_xue.gpu.kernels.event_finish_v383 import _finish_tx_v67
    from zhang_xue.gpu.kernels.event_phases_v395 import (_barrier1_finish_tx_v395,
        _barrier2_listen_polls_v395,_barrier3_timers_v395,
        _barrier3_ack_timeouts_v395,_barrier5_start_tx_v395,
        _clear_step_accumulators_v395)

    @wp.func(inline=False)
    def _prepare_starts_v422(
        nv_0: NV418_prepare_starts_v93_0,nv_1: NV418_prepare_starts_v93_1,nv_2: NV418_prepare_starts_v93_2, dims: SimDimsV67, e: int, t: int,
        tx_p: float, cca_th: float,
    ) -> wp.uint32:
        """Two phases: finish every DIFS, then select starts before any TX."""
        for r in range(dims.n_radio):
            if nv_1.radio_alive[e, r] == wp.uint8(0):
                continue
            # No MAC contention RNG, backoff or owner selection in blackout.
            if dims.neighbor82_v377 != 0 and nv_1.radio_in_blackout_v396[e, r] != wp.uint8(0):
                continue
            if int(nv_2.state[e, r]) == ST_DIFS and nv_0.deadline[e, r] == t:
                if _busy_v67(NV411_busy_v67_0(active_slot=nv_0.active_slot,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,gain=nv_0.gain,hello_pending=nv_0.hello_pending,now=nv_0.now,q_arrival=nv_1.q_arrival,q_count=nv_1.q_count,q_dst=nv_1.q_dst,q_expiry=nv_1.q_expiry),NV411_busy_v67_1(q_order=nv_1.q_order,q_type=nv_1.q_type,q_used=nv_1.q_used,radio_alive=nv_1.radio_alive,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,state=nv_2.state), dims, e, r, tx_p, cca_th) != 0:
                    nv_2.state[e, r] = wp.int8(ST_IDLE)
                    nv_0.deadline[e, r] = NEVER_US
                else:
                    exponent=int(nv_1.retries[e,r])
                    owner_pid=_candidate_owner_pid_v395(NV418_candidate_owner_pid_v395_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_purge_due=nv_0.dsdv_purge_due,frozen=nv_0.frozen,hello_pending=nv_0.hello_pending,now=nv_0.now,overflow=nv_0.overflow,pending_dst=nv_0.pending_dst,pending_entries=nv_0.pending_entries,pending_expiry=nv_0.pending_expiry,pending_seq=nv_1.pending_seq,pending_valid=nv_1.pending_valid,q_arrival=nv_1.q_arrival,q_count=nv_1.q_count,q_dst=nv_1.q_dst,q_expiry=nv_1.q_expiry),NV418_candidate_owner_pid_v395_1(q_order=nv_1.q_order,q_pid=nv_1.q_pid,q_seq=nv_1.q_seq,q_src=nv_1.q_src,q_type=nv_1.q_type,q_upstream_ttl=nv_1.q_upstream_ttl,q_used=nv_1.q_used,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,source_attempt_count=nv_2.source_attempt_count,source_attempt_expiry=nv_2.source_attempt_expiry,source_attempt_key=nv_2.source_attempt_key,stats_drop=nv_2.stats_drop,stats_ttl=nv_2.stats_ttl),dims,e,r,t)
                    if nv_0.overflow[e]!=wp.uint8(0):return wp.uint32(0)
                    if owner_pid==0:
                        # D4-08: TTL/route expired while in DIFS. No owner
                        # => no backoff and crucially no RNG consumption.
                        nv_2.state[e,r]=wp.int8(ST_IDLE)
                        nv_0.deadline[e,r]=NEVER_US
                        nv_0.frozen[e,r]=wp.uint8(0)
                        nv_0.backoff_rem[e,r]=0
                        nv_0.backoff_rem[e,r+dims.n_radio]=0
                        continue
                    same_owner=(nv_0.frozen[e,r]!=wp.uint8(0) and
                        nv_0.backoff_rem[e,r+dims.n_radio]==owner_pid)
                    if dims.route_mode==2:
                        exponent=_candidate_exponent_v395(NV418_candidate_exponent_v395_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_purge_due=nv_0.dsdv_purge_due,frozen=nv_0.frozen,hello_pending=nv_0.hello_pending,now=nv_0.now,overflow=nv_0.overflow,pending_dst=nv_0.pending_dst,pending_entries=nv_0.pending_entries,pending_expiry=nv_0.pending_expiry,pending_seq=nv_1.pending_seq,pending_valid=nv_1.pending_valid,q_arrival=nv_1.q_arrival,q_count=nv_1.q_count,q_dst=nv_1.q_dst,q_expiry=nv_1.q_expiry),NV418_candidate_exponent_v395_1(q_order=nv_1.q_order,q_pid=nv_1.q_pid,q_seq=nv_1.q_seq,q_src=nv_1.q_src,q_type=nv_1.q_type,q_upstream_ttl=nv_1.q_upstream_ttl,q_used=nv_1.q_used,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,source_attempt_count=nv_2.source_attempt_count,source_attempt_expiry=nv_2.source_attempt_expiry,source_attempt_key=nv_2.source_attempt_key,stats_drop=nv_2.stats_drop,stats_ttl=nv_2.stats_ttl),dims,e,r,t)
                        if nv_0.overflow[e]!=wp.uint8(0):return wp.uint32(0)
                    if same_owner:
                        rem=nv_0.backoff_rem[e,r]
                    else:
                        rem=_rand_slot_v67(nv_1.rng,dims,e,r,exponent)*dims.slot_us
                        nv_0.backoff_rem[e,r+dims.n_radio]=owner_pid
                    nv_0.backoff_rem[e,r]=rem
                    nv_0.frozen[e, r] = wp.uint8(0)
                    nv_2.state[e, r] = wp.int8(ST_BACKOFF)
                    nv_0.deadline[e, r] = t + rem
        ready = wp.uint32(0)
        for r in range(dims.n_radio):
            if nv_1.radio_alive[e, r] == wp.uint8(0) or nv_0.deadline[e, r] != t:
                continue
            if dims.neighbor82_v377 != 0 and nv_1.radio_in_blackout_v396[e, r] != wp.uint8(0):
                continue
            st = int(nv_2.state[e, r])
            if st == ST_SIFS:
                ready = ready | (wp.uint32(1) << wp.uint32(r))
            elif st == ST_BACKOFF and _busy_v67(NV411_busy_v67_0(active_slot=nv_0.active_slot,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,gain=nv_0.gain,hello_pending=nv_0.hello_pending,now=nv_0.now,q_arrival=nv_1.q_arrival,q_count=nv_1.q_count,q_dst=nv_1.q_dst,q_expiry=nv_1.q_expiry),NV411_busy_v67_1(q_order=nv_1.q_order,q_type=nv_1.q_type,q_used=nv_1.q_used,radio_alive=nv_1.radio_alive,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,state=nv_2.state), dims, e, r, tx_p, cca_th) == 0:
                # Selection may discard a stale retry/expired route. Re-read ownership
                # afterward so pending HELLO can use the completed backoff.
                chosen = _select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,dsdv_purge_due=nv_0.dsdv_purge_due,frozen=nv_0.frozen,now=nv_0.now,overflow=nv_0.overflow,pending_dst=nv_0.pending_dst,pending_entries=nv_0.pending_entries,pending_expiry=nv_0.pending_expiry,pending_seq=nv_1.pending_seq,pending_valid=nv_1.pending_valid,q_count=nv_1.q_count,q_dst=nv_1.q_dst,q_expiry=nv_1.q_expiry,q_order=nv_1.q_order),NV411_select_routable_slot_v67_1(q_pid=nv_1.q_pid,q_seq=nv_1.q_seq,q_src=nv_1.q_src,q_type=nv_1.q_type,q_upstream_ttl=nv_1.q_upstream_ttl,q_used=nv_1.q_used,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,source_attempt_count=nv_2.source_attempt_count,source_attempt_expiry=nv_2.source_attempt_expiry,source_attempt_key=nv_2.source_attempt_key,stats_drop=nv_2.stats_drop,stats_ttl=nv_2.stats_ttl), dims, e, r, t)
                retry_owns_slot = int(nv_1.retries[e, r]) > 0 and int(nv_0.active_slot[e, r]) >= 0
                if chosen >= 0 or (nv_0.hello_pending[e, r] != wp.uint8(0) and not retry_owns_slot):
                    ready = ready | (wp.uint32(1) << wp.uint32(r))
                else:
                    # V422: channel is idle, but no eligible DATA/HELLO remains.
                    # Do not preserve an owner or create a busy-CCA retry poll.
                    nv_0.frozen[e,r]=wp.uint8(0)
                    nv_0.backoff_rem[e,r]=0
                    nv_0.backoff_rem[e,r+dims.n_radio]=0
        return ready

    @wp.func(inline=False)
    def _step_v422_lane(
        e: int,
        nv_0: NV418_step_v67_lane_0,nv_1: NV418_step_v67_lane_1,nv_2: NV418_step_v67_lane_2,nv_3: NV418_step_v67_lane_3,nv_4: NV418_step_v67_lane_4,nv_5: NV418_step_v67_lane_5,nv_6: NV418_step_v67_lane_6,nv_7: NV418_step_v67_lane_7,nv_8: NV418_step_v67_lane_8,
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
        if nv_4.overflow[e] != wp.uint8(0):
            return
        if nv_3.now[e] < 0 or nv_3.now[e] >= NEVER_US - dur_us:
            nv_4.overflow[e] = wp.uint8(1)
            return
        end_t = nv_3.now[e] + dur_us
        if dims.route_mode==2:
            # A new constant-channel window may have new gains/blackout/power.
            # The prior window's no-carrier-change proof no longer holds.
            # Resume at the first ORIGINAL polling slot strictly after now;
            # if still busy, barrier2 can coalesce again using current frames.
            for r in range(dims.n_radio):
                idx=r+dims.n_radio
                due=nv_7.source_listen_poll_due[e,idx]
                if (nv_5.radio_alive[e,r]!=wp.uint8(0) and due!=NEVER_US and
                        due>nv_3.now[e]+dims.slot_us):
                    phase=(due-nv_3.now[e])%dims.slot_us
                    wait=phase if phase>0 else dims.slot_us
                    nv_7.source_listen_poll_due[e,idx]=nv_3.now[e]+wait
        # B-05: Xue on-board store-and-forward. For Neighbor82 ONLY, a
        # blackout does not consume the radio DATA packet TTL or pending ACK
        # watermark lifetime. Shift both deadlines by the elapsed simulated
        # blackout duration before source event-expiration is evaluated.
        # This is not applied to frozen source DSDV/SimPy parity mode.
        if dims.neighbor82_v377!=0:
            for r in range(dims.n_radio):
                if nv_5.radio_in_blackout_v396[e,r]==wp.uint8(0):
                    continue
                # D4-10: a completed final TX aborted in ACK-wait counts
                # as a retry when blackout makes ACK reception impossible.
                if (int(nv_7.state[e,r])==ST_WAIT_ACK or
                        nv_8.wait_ack_deadline[e,r]!=NEVER_US):
                    slot=int(nv_0.active_slot[e,r])
                    if slot>=0 and slot<dims.q_cap and nv_5.q_used[e,r,slot]!=wp.uint8(0):
                        _handle_ack_timeout_v395(NV411_handle_ack_timeout_v395_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,deadline=nv_0.deadline,frozen=nv_2.frozen,next_hop=nv_3.next_hop,now=nv_3.now,overflow=nv_4.overflow,pending_dst=nv_4.pending_dst,pending_entries=nv_4.pending_entries,pending_expiry=nv_4.pending_expiry,pending_seq=nv_4.pending_seq,pending_valid=nv_4.pending_valid,q_count=nv_5.q_count,q_dst=nv_5.q_dst,q_order=nv_5.q_order),NV411_handle_ack_timeout_v395_1(q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type,q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,retries=nv_6.retries,route_dist=nv_6.route_dist,route_expiry=nv_6.route_expiry,route_hop=nv_6.route_hop,route_mask=nv_6.route_mask,source_attempt_count=nv_7.source_attempt_count,source_attempt_expiry=nv_7.source_attempt_expiry,source_attempt_key=nv_7.source_attempt_key,state=nv_7.state,stats_drop=nv_7.stats_drop),NV411_handle_ack_timeout_v395_2(stats_retry=nv_8.stats_retry,wait_ack_deadline=nv_8.wait_ack_deadline,wait_ack_nh=nv_8.wait_ack_nh,wait_ack_pid=nv_8.wait_ack_pid),dims,e,r,int(nv_3.now[e]),1)
                        if nv_4.overflow[e]!=wp.uint8(0):return
                suspend_ack_wait_v399(nv_0.active_slot,nv_0.deadline,nv_3.next_hop,nv_5.q_used,nv_6.retries,nv_7.state,nv_8.tx_pkt_id,nv_8.wait_ack_deadline,nv_8.wait_ack_nh,nv_8.wait_ack_pid,dims,e,r)
                nv_7.source_listen_poll_due[e,r]=NEVER_US
                nv_7.source_listen_poll_due[e,r+dims.n_radio]=NEVER_US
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
                        nv_0.direct_ack_due[e,ack_idx]=NEVER_US
                        nv_0.direct_ack_end[e,ack_idx]=NEVER_US
                        nv_0.direct_ack_dst[e,ack_idx]=wp.int8(-1)
                        nv_1.direct_ack_pid[e,ack_idx]=-1
                        nv_1.direct_ack_power_v392[e,ack_idx]=0.0
                # Entry into a radio blackout aborts any ongoing MAIN RF
                # frame BEFORE subtracting its carry from this tick.  Its
                # prefix was already billed last tick, but no new airtime is
                # transmitted after blackout starts. Keep the DATA in FIFO.
                # Clear any receiver locked onto r (main TX or route_mode==2 direct_ack sidecar).
                for rx in range(dims.n_radio):
                    if int(nv_6.rx_lock[e,rx])==r:
                        nv_6.rx_lock[e,rx]=wp.int8(-1)
                        nv_6.rx_lock_direct_ack[e,rx]=wp.uint8(0)
                        nv_6.rx_corrupt[e,rx]=wp.uint8(0)
                        nv_7.rx_sig[e,rx]=0.0
                        nv_6.rx_interf[e,rx]=0.0
                        nv_6.rx_lock_dur_us[e,rx]=0
                        nv_7.rx_sig_energy[e,rx]=0.0
                        nv_6.rx_interf_energy[e,rx]=0.0
                        nv_6.rx_interf_inst[e,rx]=0.0
                st=int(nv_7.state[e,r])
                if st==ST_TX or st==ST_TX_ACK:
                    abort_main_tx_on_blackout_v408(NV411_abort_main_tx_on_blackout_v408_0(ack_dst=nv_0.ack_dst,ack_pid=nv_0.ack_pid,active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,deadline=nv_0.deadline,frozen=nv_2.frozen,next_hop=nv_3.next_hop,now=nv_3.now,q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type,q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,retries=nv_6.retries,source_attempt_count=nv_7.source_attempt_count),NV411_abort_main_tx_on_blackout_v408_1(source_attempt_expiry=nv_7.source_attempt_expiry,source_attempt_key=nv_7.source_attempt_key,state=nv_7.state,tx_pkt_id=nv_8.tx_pkt_id),dims,e,r)
                elif st==ST_DIFS or st==ST_BACKOFF or st==ST_SIFS:
                    if st==ST_SIFS:
                        nv_0.ack_dst[e,r]=wp.int8(-1)
                        nv_0.ack_pid[e,r]=-1
                    # Freeze the remaining backoff for the same owner; never
                    # draw a fresh random slot while the radio is blackout.
                    if st==ST_BACKOFF:
                        left=nv_0.deadline[e,r]-nv_3.now[e]
                        if left>=0:
                            nv_0.backoff_rem[e,r]=left
                        nv_2.frozen[e,r]=wp.uint8(1)
                    nv_7.state[e,r]=wp.int8(ST_IDLE)
                    nv_0.deadline[e,r]=NEVER_US
                for q in range(dims.q_cap):
                    if nv_5.q_used[e,r,q]!=wp.uint8(0):
                        old=nv_5.q_expiry[e,r,q]
                        if (old>nv_3.now[e] and old<NEVER_US-dur_us and
                                (int(nv_5.q_type[e,r,q])==PKT_DATA or
                                 int(nv_5.q_type[e,r,q])==PKT_E2E_ACK)):
                            nv_5.q_expiry[e,r,q]=old+dur_us
                            nv_5.q_expiry[e,r,q+3*dims.q_cap]+=dur_us
                            # Preserve lifetime of the *existing* MAC attempt
                            # record, without resetting count/CW after blackout.
                            if (dims.route_mode==2 and int(nv_5.q_type[e,r,q])==PKT_DATA):
                                org=int(nv_5.q_src[e,r,q]);seq=int(nv_5.q_seq[e,r,q])
                                if org>=0 and org<dims.n_radio and seq>0:
                                    b=_source_attempt_bucket_v318(nv_7.source_attempt_expiry,nv_7.source_attempt_key,e,r,org,seq,nv_3.now[e])
                                    if b>=0 and nv_7.source_attempt_key[e,r,org,b]==seq:
                                        nv_7.source_attempt_expiry[e,r,org,b]=old+dur_us
                if r<dims.n_uav:
                    for p in range(dims.p_cap):
                        if nv_4.pending_valid[e,r,p]==wp.uint8(1):
                            old=nv_4.pending_expiry[e,r,p]
                            if old>nv_3.now[e] and old<NEVER_US-dur_us:
                                nv_4.pending_expiry[e,r,p]=old+dur_us
        nv_8.tx_power_current[e] = tx_p
        ev = int(0)
        completed = int(0)
        for r in range(dims.n_radio):
            # Finish credits the full frame. Subtract the carried prefix
            # already billed in prior windows; add any current prefix left
            # unfinished at the end of this window.
            carry_us=_carry_airtime_v67(nv_0.active_slot,nv_0.deadline,nv_3.now,nv_5.q_entries,nv_5.q_type,nv_5.radio_alive,nv_7.state,dims,e,r)
            nv_8.tx_airtime[e, r] -= carry_us
            if int(nv_7.state[e,r])==ST_TX and nv_3.next_hop[e,r]>=0:
                active=int(nv_0.active_slot[e,r])
                if active>=0 and int(nv_5.q_type[e,r,active])==PKT_DATA:
                    nv_0.data_tx_airtime_us[e,r] -= carry_us
                    if dims.data_power_control != 0:
                        nv_0.data_extra_energy_j[e,r] -= (nv_2.frame_tx_power[e,r]-tx_p)*(dims.pa_slope * 1.0e-6)*float(carry_us)
            if int(nv_7.state[e,r]) == ST_TX and nv_3.next_hop[e,r] < 0:
                nv_3.hello_tx_airtime_us[e,r] -= carry_us
                if dims.hello_power_control != 0:
                    nv_3.hello_extra_energy_j[e,r] -= (nv_2.frame_tx_power[e,r]-tx_p) * (dims.pa_slope * 1.0e-6) * float(carry_us)
            apply_ack_carry_energy_v392(nv_0.ack_extra_energy_j_v392,nv_0.active_slot,nv_0.direct_ack_end,nv_1.direct_ack_power_v392,nv_2.frame_tx_power,nv_3.next_hop,nv_3.now,nv_5.q_type,nv_5.radio_alive,nv_7.state,dims,e,r,carry_us,tx_p,-1.0)
            if dims.route_mode == 2:
                nv_8.tx_airtime[e,r] -= _v316_direct_ack_airtime_carry(nv_0.direct_ack_end,nv_3.now,nv_5.radio_alive,dims,e,r)
            # Movement can deplete a radio between MAC windows. The event
            # scheduler skips it, so its pending frame cannot release locks.
            tx = int(nv_6.rx_lock[e, r])
            if tx >= 0:
                if nv_5.radio_alive[e, tx] == wp.uint8(0) or nv_5.radio_alive[e, r] == wp.uint8(0):
                    nv_6.rx_lock[e, r] = wp.int8(-1)
                    nv_6.rx_corrupt[e, r] = wp.uint8(0)
                    nv_7.rx_sig[e, r] = 0.0
                    nv_6.rx_interf[e, r] = 0.0
                    nv_6.rx_lock_direct_ack[e, r] = wp.uint8(0)
                else:
                    # A frame can span two constant-channel mission ticks.
                    # Both channel blocks must meet the decode threshold.
                    # Preserve failures from the previous block, then use
                    # current received power and peak interference from this
                    # block only. A corrupt live frame keeps its lock until
                    # it ends; there is no late capture.
                    if dims.overlap_weighted_sinr_optin != 0:
                        _flush_rx_interf_v307(nv_6.rx_interf_energy,nv_6.rx_interf_inst,nv_6.rx_interf_last_us,nv_7.rx_sig,nv_7.rx_sig_energy,e,r,nv_3.now[e])
                        # The receiver integrates desired power too, if gain
                        # changed between mission windows.
                        nv_7.rx_sig[e, r] = _v337_main_tx_w(nv_2.frame_tx_power,nv_7.state,dims,e,tx,tx_p) * nv_2.gain[e, tx, r]
                        nv_6.rx_interf_inst[e, r] = _sum_interf_v67(nv_0.direct_ack_end,nv_1.direct_ack_power_v392,nv_1.dsdv_purge_due,nv_2.frame_tx_power,nv_2.gain,nv_3.now,nv_5.radio_alive,nv_6.rx_lock_direct_ack,nv_7.state,dims,e,r,tx,tx_p)
                    else:
                        prior_ok = nv_7.rx_sig[e, r] >= (noise_w + nv_6.rx_interf[e, r]) * snr_th
                        signal = _v337_main_tx_w(nv_2.frame_tx_power,nv_7.state,dims,e,tx,tx_p) * nv_2.gain[e, tx, r]
                        interf = _sum_interf_v67(nv_0.direct_ack_end,nv_1.direct_ack_power_v392,nv_1.dsdv_purge_due,nv_2.frame_tx_power,nv_2.gain,nv_3.now,nv_5.radio_alive,nv_6.rx_lock_direct_ack,nv_7.state, dims, e, r, tx, tx_p)
                        if not prior_ok or signal <= 0.0 or signal < (noise_w + interf) * snr_th:
                            nv_6.rx_corrupt[e, r] = wp.uint8(1)
                        nv_7.rx_sig[e, r] = signal
                        nv_6.rx_interf[e, r] = interf
            _arm_idle_v67(NV418_arm_idle_v67_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,deadline=nv_0.deadline,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_1.direct_ack_power_v392,dsdv_ctrl_arrival=nv_1.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_1.dsdv_ctrl_head,dsdv_ctrl_ids=nv_1.dsdv_ctrl_ids,dsdv_feed_poll_phase=nv_1.dsdv_feed_poll_phase,dsdv_purge_due=nv_1.dsdv_purge_due,frame_tx_power=nv_2.frame_tx_power,frozen=nv_2.frozen,gain=nv_2.gain,hello_pending=nv_3.hello_pending,now=nv_3.now,overflow=nv_4.overflow,pending_dst=nv_4.pending_dst,pending_entries=nv_4.pending_entries),NV418_arm_idle_v67_1(pending_expiry=nv_4.pending_expiry,pending_seq=nv_4.pending_seq,pending_valid=nv_4.pending_valid,q_arrival=nv_4.q_arrival,q_count=nv_5.q_count,q_dst=nv_5.q_dst,q_expiry=nv_5.q_expiry,q_order=nv_5.q_order,q_pid=nv_5.q_pid,q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type,q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,radio_alive=nv_5.radio_alive,radio_in_blackout_v396=nv_5.radio_in_blackout_v396,retries=nv_6.retries,route_expiry=nv_6.route_expiry),NV418_arm_idle_v67_2(route_hop=nv_6.route_hop,source_attempt_count=nv_7.source_attempt_count,source_attempt_expiry=nv_7.source_attempt_expiry,source_attempt_key=nv_7.source_attempt_key,source_listen_poll_due=nv_7.source_listen_poll_due,state=nv_7.state,stats_drop=nv_7.stats_drop,stats_ttl=nv_8.stats_ttl,wait_ack_deadline=nv_8.wait_ack_deadline), dims, e, r, nv_3.now[e], tx_p, cca_th)
            if nv_4.overflow[e]!=wp.uint8(0):return
        while ev <= max_ev:
            t_min = end_t + 1
            for r in range(dims.n_radio):
                if nv_5.radio_alive[e, r] == wp.uint8(0):
                    continue
                if nv_2.hello_due[e, r] < t_min:
                    t_min = nv_2.hello_due[e, r]
                if dims.route_mode == 2:
                    if nv_7.source_listen_poll_due[e,r + dims.n_radio] < t_min:
                        t_min = nv_7.source_listen_poll_due[e,r + dims.n_radio]
                    if nv_7.source_listen_poll_due[e,r] < t_min:
                        t_min = nv_7.source_listen_poll_due[e,r]
                    for ack_k in range(SOURCE_PHY_ACK_CAP):
                        ack_index = r + ack_k*dims.n_radio
                        if nv_0.direct_ack_due[e,ack_index] < t_min:
                            t_min=nv_0.direct_ack_due[e,ack_index]
                        if nv_0.direct_ack_end[e,ack_index] < t_min:
                            t_min=nv_0.direct_ack_end[e,ack_index]
                if dims.route_mode == 2 and nv_1.dsdv_purge_due[e, r] < t_min:
                    t_min = nv_1.dsdv_purge_due[e, r]
                if dims.route_mode == 2 and nv_1.dsdv_purge_due[e, r + dims.n_radio] < t_min:
                    t_min = nv_1.dsdv_purge_due[e, r + dims.n_radio]
                if nv_0.deadline[e, r] < t_min:
                    t_min = nv_0.deadline[e, r]
                if dims.decouple_wait_ack != 0 and nv_8.wait_ack_deadline[e, r] < t_min:
                    t_min = nv_8.wait_ack_deadline[e, r]
            if t_min > end_t:
                completed = 1
                break
            if ev == max_ev:
                break
            if dims.route_mode == 2:
                # Integrate all ongoing main and PHY sidecar frames up to the
                # event instant BEFORE any TX/ACK begins/ends at that timestamp.
                _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=nv_0.active_slot,direct_ack_dst=nv_0.direct_ack_dst,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_1.direct_ack_power_v392,dsdv_ctrl_arrival=nv_1.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_1.dsdv_ctrl_head,dsdv_ctrl_ids=nv_1.dsdv_ctrl_ids,dsdv_purge_due=nv_1.dsdv_purge_due,frame_tx_power=nv_2.frame_tx_power,gain=nv_2.gain,hello_pending=nv_3.hello_pending,next_hop=nv_3.next_hop,now=nv_3.now,q_arrival=nv_4.q_arrival,q_count=nv_5.q_count),NV411_source_overlap_energy_v384_1(q_dst=nv_5.q_dst,q_expiry=nv_5.q_expiry,q_order=nv_5.q_order,q_type=nv_5.q_type,q_used=nv_5.q_used,radio_alive=nv_5.radio_alive,radio_in_blackout_v396=nv_5.radio_in_blackout_v396,retries=nv_6.retries,route_expiry=nv_6.route_expiry,route_hop=nv_6.route_hop,rx_decoded_airtime_us=nv_6.rx_decoded_airtime_us,rx_interf_energy=nv_6.rx_interf_energy,rx_interf_last_us=nv_6.rx_interf_last_us,rx_rf_exposure_v383=nv_7.rx_rf_exposure_v383,state=nv_7.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=nv_8.tx_union_airtime_us_v388,overflow=nv_4.overflow),dims,e,t_min,tx_p,cca_th,noise_w*snr_th)
            nv_3.now[e] = t_min
            ev = ev + 1
            _barrier1_finish_tx_v395(NV418_barrier1_finish_tx_v395_0(ack_dst=nv_0.ack_dst,ack_extra_energy_j_v392=nv_0.ack_extra_energy_j_v392,ack_origin_gen=nv_0.ack_origin_gen,ack_pid=nv_0.ack_pid,active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,data_extra_energy_j=nv_0.data_extra_energy_j,data_tx_airtime_us=nv_0.data_tx_airtime_us,deadline=nv_0.deadline,delivered_ack_ptr=nv_0.delivered_ack_ptr,delivered_ack_seq=nv_0.delivered_ack_seq,delivered_ptr=nv_0.delivered_ptr,delivered_seq=nv_0.delivered_seq,direct_ack_dst=nv_0.direct_ack_dst,direct_ack_due=nv_0.direct_ack_due,direct_ack_end=nv_0.direct_ack_end,direct_ack_pid=nv_1.direct_ack_pid,direct_ack_power_v392=nv_1.direct_ack_power_v392),NV418_barrier1_finish_tx_v395_1(dsdv_active_trigger_id=nv_1.dsdv_active_trigger_id,dsdv_control_enqueued=nv_1.dsdv_control_enqueued,dsdv_control_lost=nv_1.dsdv_control_lost,dsdv_ctrl_arrival=nv_1.dsdv_ctrl_arrival,dsdv_ctrl_count=nv_1.dsdv_ctrl_count,dsdv_ctrl_head=nv_1.dsdv_ctrl_head,dsdv_ctrl_ids=nv_1.dsdv_ctrl_ids,dsdv_delivered_bitmap=nv_1.dsdv_delivered_bitmap,dsdv_feed_poll_phase=nv_1.dsdv_feed_poll_phase,dsdv_last_nh=nv_1.dsdv_last_nh,dsdv_purge_due=nv_1.dsdv_purge_due,dsdv_seen_ids=nv_1.dsdv_seen_ids,dsdv_trigger_rebroadcast=nv_1.dsdv_trigger_rebroadcast,dsdv_trigger_rx=nv_1.dsdv_trigger_rx,frame_tx_power=nv_2.frame_tx_power,frozen=nv_2.frozen,gain=nv_2.gain,gcs_last_rx_us=nv_2.gcs_last_rx_us),NV418_barrier1_finish_tx_v395_2(gcs_latest=nv_2.gcs_latest,gcs_max_gain_v364=nv_2.gcs_max_gain_v364,gcs_max_neg_hwm=nv_2.gcs_max_neg_hwm,gcs_max_pos_hwm=nv_2.gcs_max_pos_hwm,gcs_novel_evidence_v362=nv_2.gcs_novel_evidence_v362,gcs_trigger_gen=nv_2.gcs_trigger_gen,gcs_trigger_rx_us=nv_2.gcs_trigger_rx_us,hello_active_at_us=nv_2.hello_active_at_us,hello_active_pose=nv_2.hello_active_pose,hello_active_xyz=nv_2.hello_active_xyz,hello_dv_dist=nv_2.hello_dv_dist,hello_dv_hop=nv_2.hello_dv_hop,hello_dv_mask=nv_2.hello_dv_mask,hello_dv_seq=nv_3.hello_dv_seq,hello_extra_energy_j=nv_3.hello_extra_energy_j,hello_pending=nv_3.hello_pending,hello_rng=nv_3.hello_rng,hello_rx_at_us=nv_3.hello_rx_at_us),NV418_barrier1_finish_tx_v395_3(hello_rx_pose=nv_3.hello_rx_pose,hello_rx_xyz=nv_3.hello_rx_xyz,hello_tx_airtime_us=nv_3.hello_tx_airtime_us,ledger_gen=nv_3.ledger_gen,ledger_neg=nv_3.ledger_neg,ledger_pos=nv_3.ledger_pos,ledger_rx_age_s=nv_3.ledger_rx_age_s,mission_epoch_us=nv_3.mission_epoch_us,next_hop=nv_3.next_hop,next_pid=nv_3.next_pid,now=nv_3.now,overflow=nv_4.overflow,pdr_cohort_v308_enabled=nv_4.pdr_cohort_v308_enabled,pdr_expiry=nv_4.pdr_expiry,pdr_expiry_v308=nv_4.pdr_expiry_v308,pdr_gcs_received=nv_4.pdr_gcs_received,pdr_invalid=nv_4.pdr_invalid,pdr_offer_idx=nv_4.pdr_offer_idx),NV418_barrier1_finish_tx_v395_4(pdr_seq=nv_4.pdr_seq,pdr_seq_v308=nv_4.pdr_seq_v308,peer_max_gain_v364=nv_4.peer_max_gain_v364,peer_novel_evidence_v364=nv_4.peer_novel_evidence_v364,pending_dst=nv_4.pending_dst,pending_entries=nv_4.pending_entries,pending_expiry=nv_4.pending_expiry,pending_seq=nv_4.pending_seq,pending_valid=nv_4.pending_valid,pending_word0=nv_4.pending_word0,q_arrival=nv_4.q_arrival,q_count=nv_5.q_count,q_dst=nv_5.q_dst,q_entries=nv_5.q_entries,q_expiry=nv_5.q_expiry,q_hops=nv_5.q_hops,q_order=nv_5.q_order,q_pid=nv_5.q_pid),NV418_barrier1_finish_tx_v395_5(q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type,q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,q_visited=nv_5.q_visited,q_word0=nv_5.q_word0,q_word1=nv_5.q_word1,radio_alive=nv_5.radio_alive,radio_in_blackout_v396=nv_5.radio_in_blackout_v396,received_pid=nv_5.received_pid,received_ptr=nv_6.received_ptr,retries=nv_6.retries,route_dist=nv_6.route_dist,route_expiry=nv_6.route_expiry,route_hop=nv_6.route_hop,route_mask=nv_6.route_mask,route_seq=nv_6.route_seq),NV418_barrier1_finish_tx_v395_6(route_xyz=nv_6.route_xyz,rx_corrupt=nv_6.rx_corrupt,rx_decoded_airtime_us=nv_6.rx_decoded_airtime_us,rx_interf=nv_6.rx_interf,rx_interf_energy=nv_6.rx_interf_energy,rx_interf_inst=nv_6.rx_interf_inst,rx_interf_last_us=nv_6.rx_interf_last_us,rx_lock=nv_6.rx_lock,rx_lock_direct_ack=nv_6.rx_lock_direct_ack,rx_lock_dur_us=nv_6.rx_lock_dur_us,rx_rf_exposure_v383=nv_7.rx_rf_exposure_v383,rx_sig=nv_7.rx_sig,rx_sig_energy=nv_7.rx_sig_energy,source_bench_delivered=nv_7.source_bench_delivered,source_bench_enabled=nv_7.source_bench_enabled,source_direct_ack_last_sinr_db=nv_7.source_direct_ack_last_sinr_db,source_direct_ack_phy_fail=nv_7.source_direct_ack_phy_fail,source_direct_ack_phy_ok=nv_7.source_direct_ack_phy_ok),NV418_barrier1_finish_tx_v395_7(state=nv_7.state,stats_control_generated_v312=nv_7.stats_control_generated_v312,stats_drop=nv_7.stats_drop,stats_e2e=nv_7.stats_e2e,stats_gcs=nv_7.stats_gcs,stats_gcs_delivery_bits_v312=nv_7.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=nv_8.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=nv_8.stats_gcs_hops_v312,stats_loop=nv_8.stats_loop,stats_mac_ack=nv_8.stats_mac_ack,stats_peer=nv_8.stats_peer,stats_ttl=nv_8.stats_ttl,tx_airtime=nv_8.tx_airtime,tx_arrival_next=nv_8.tx_arrival_next,tx_pkt_id=nv_8.tx_pkt_id,tx_power_current=nv_8.tx_power_current,wait_ack_deadline=nv_8.wait_ack_deadline,wait_ack_nh=nv_8.wait_ack_nh),NV418_barrier1_finish_tx_v395_8(wait_ack_pid=nv_8.wait_ack_pid),dims,e,t_min,noise_w,snr_th)
            if nv_4.overflow[e]!=wp.uint8(0):break
            _barrier2_listen_polls_v395(NV418_barrier2_listen_polls_v395_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,deadline=nv_0.deadline,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_1.direct_ack_power_v392,dsdv_ctrl_arrival=nv_1.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_1.dsdv_ctrl_head,dsdv_ctrl_ids=nv_1.dsdv_ctrl_ids,dsdv_purge_due=nv_1.dsdv_purge_due,frame_tx_power=nv_2.frame_tx_power,frozen=nv_2.frozen,gain=nv_2.gain,hello_pending=nv_3.hello_pending,now=nv_3.now,q_arrival=nv_4.q_arrival,q_count=nv_5.q_count,q_dst=nv_5.q_dst,q_expiry=nv_5.q_expiry),NV418_barrier2_listen_polls_v395_1(q_order=nv_5.q_order,q_type=nv_5.q_type,q_used=nv_5.q_used,radio_alive=nv_5.radio_alive,radio_in_blackout_v396=nv_5.radio_in_blackout_v396,retries=nv_6.retries,route_expiry=nv_6.route_expiry,route_hop=nv_6.route_hop,source_listen_poll_due=nv_7.source_listen_poll_due,state=nv_7.state),dims,e,t_min,tx_p,cca_th)
            _barrier3_timers_v395(NV418_barrier3_timers_v395_0(direct_ack_due=nv_0.direct_ack_due,direct_ack_end=nv_0.direct_ack_end,dsdv_control_enqueued=nv_1.dsdv_control_enqueued,dsdv_control_lost=nv_1.dsdv_control_lost,dsdv_ctrl_arrival=nv_1.dsdv_ctrl_arrival,dsdv_ctrl_count=nv_1.dsdv_ctrl_count,dsdv_ctrl_head=nv_1.dsdv_ctrl_head,dsdv_ctrl_ids=nv_1.dsdv_ctrl_ids,dsdv_last_nh=nv_1.dsdv_last_nh,dsdv_purge_due=nv_1.dsdv_purge_due,dsdv_trigger_generated=nv_1.dsdv_trigger_generated,hello_due=nv_2.hello_due,hello_pending=nv_3.hello_pending,hello_rng=nv_3.hello_rng,next_pid=nv_3.next_pid,now=nv_3.now,overflow=nv_4.overflow,pending_dst=nv_4.pending_dst),NV418_barrier3_timers_v395_1(pending_entries=nv_4.pending_entries,pending_expiry=nv_4.pending_expiry,pending_seq=nv_4.pending_seq,pending_valid=nv_4.pending_valid,q_arrival=nv_4.q_arrival,q_count=nv_5.q_count,q_dst=nv_5.q_dst,q_expiry=nv_5.q_expiry,q_order=nv_5.q_order,q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type,q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,radio_alive=nv_5.radio_alive,radio_in_blackout_v396=nv_5.radio_in_blackout_v396,route_dist=nv_6.route_dist,route_expiry=nv_6.route_expiry),NV418_barrier3_timers_v395_2(route_hop=nv_6.route_hop,route_mask=nv_6.route_mask,route_seq=nv_6.route_seq,stats_control_generated_v312=nv_7.stats_control_generated_v312,stats_ttl=nv_8.stats_ttl,tx_arrival_next=nv_8.tx_arrival_next),dims,e,t_min)
            if nv_4.overflow[e]!=wp.uint8(0):break
            _barrier3_ack_timeouts_v395(NV418_barrier3_ack_timeouts_v395_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,deadline=nv_0.deadline,frozen=nv_2.frozen,next_hop=nv_3.next_hop,now=nv_3.now,overflow=nv_4.overflow,pending_dst=nv_4.pending_dst,pending_entries=nv_4.pending_entries,pending_expiry=nv_4.pending_expiry,pending_seq=nv_4.pending_seq,pending_valid=nv_4.pending_valid,q_count=nv_5.q_count,q_dst=nv_5.q_dst,q_order=nv_5.q_order,q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type),NV418_barrier3_ack_timeouts_v395_1(q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,radio_alive=nv_5.radio_alive,retries=nv_6.retries,route_dist=nv_6.route_dist,route_expiry=nv_6.route_expiry,route_hop=nv_6.route_hop,route_mask=nv_6.route_mask,source_attempt_count=nv_7.source_attempt_count,source_attempt_expiry=nv_7.source_attempt_expiry,source_attempt_key=nv_7.source_attempt_key,state=nv_7.state,stats_drop=nv_7.stats_drop,stats_retry=nv_8.stats_retry,wait_ack_deadline=nv_8.wait_ack_deadline,wait_ack_nh=nv_8.wait_ack_nh,wait_ack_pid=nv_8.wait_ack_pid),dims,e,t_min)
            if nv_4.overflow[e]!=wp.uint8(0):break
            ready_mask=_prepare_starts_v422(NV418_prepare_starts_v93_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,deadline=nv_0.deadline,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_1.direct_ack_power_v392,dsdv_ctrl_arrival=nv_1.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_1.dsdv_ctrl_head,dsdv_ctrl_ids=nv_1.dsdv_ctrl_ids,dsdv_purge_due=nv_1.dsdv_purge_due,frame_tx_power=nv_2.frame_tx_power,frozen=nv_2.frozen,gain=nv_2.gain,hello_pending=nv_3.hello_pending,now=nv_3.now,overflow=nv_4.overflow,pending_dst=nv_4.pending_dst,pending_entries=nv_4.pending_entries,pending_expiry=nv_4.pending_expiry),NV418_prepare_starts_v93_1(pending_seq=nv_4.pending_seq,pending_valid=nv_4.pending_valid,q_arrival=nv_4.q_arrival,q_count=nv_5.q_count,q_dst=nv_5.q_dst,q_expiry=nv_5.q_expiry,q_order=nv_5.q_order,q_pid=nv_5.q_pid,q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type,q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,radio_alive=nv_5.radio_alive,radio_in_blackout_v396=nv_5.radio_in_blackout_v396,retries=nv_6.retries,rng=nv_6.rng,route_expiry=nv_6.route_expiry),NV418_prepare_starts_v93_2(route_hop=nv_6.route_hop,source_attempt_count=nv_7.source_attempt_count,source_attempt_expiry=nv_7.source_attempt_expiry,source_attempt_key=nv_7.source_attempt_key,state=nv_7.state,stats_drop=nv_7.stats_drop,stats_ttl=nv_8.stats_ttl),dims,e,t_min,tx_p,cca_th)
            if nv_4.overflow[e]!=wp.uint8(0):break
            _barrier5_start_tx_v395(NV418_barrier5_start_tx_v395_0(ack_dst=nv_0.ack_dst,ack_pid=nv_0.ack_pid,ack_power_setting_v392=nv_0.ack_power_setting_v392,active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,data_power_setting=nv_0.data_power_setting,deadline=nv_0.deadline,direct_ack_dst=nv_0.direct_ack_dst,direct_ack_due=nv_0.direct_ack_due,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_1.direct_ack_power_v392,dsdv_active_trigger_id=nv_1.dsdv_active_trigger_id,dsdv_ctrl_arrival=nv_1.dsdv_ctrl_arrival,dsdv_ctrl_count=nv_1.dsdv_ctrl_count,dsdv_ctrl_head=nv_1.dsdv_ctrl_head,dsdv_ctrl_ids=nv_1.dsdv_ctrl_ids,dsdv_purge_due=nv_1.dsdv_purge_due,frame_tx_power=nv_2.frame_tx_power),NV418_barrier5_start_tx_v395_1(frozen=nv_2.frozen,gain=nv_2.gain,hello_active_at_us=nv_2.hello_active_at_us,hello_active_pose=nv_2.hello_active_pose,hello_active_xyz=nv_2.hello_active_xyz,hello_dv_dist=nv_2.hello_dv_dist,hello_dv_hop=nv_2.hello_dv_hop,hello_dv_mask=nv_2.hello_dv_mask,hello_dv_seq=nv_3.hello_dv_seq,hello_offer_pose=nv_3.hello_offer_pose,hello_pending=nv_3.hello_pending,hello_power_setting=nv_3.hello_power_setting,next_hop=nv_3.next_hop,next_pid=nv_3.next_pid,now=nv_3.now,overflow=nv_4.overflow,pending_dst=nv_4.pending_dst,pending_entries=nv_4.pending_entries),NV418_barrier5_start_tx_v395_2(pending_expiry=nv_4.pending_expiry,pending_seq=nv_4.pending_seq,pending_valid=nv_4.pending_valid,q_arrival=nv_4.q_arrival,q_count=nv_5.q_count,q_dst=nv_5.q_dst,q_entries=nv_5.q_entries,q_expiry=nv_5.q_expiry,q_order=nv_5.q_order,q_pid=nv_5.q_pid,q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type,q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,radio_alive=nv_5.radio_alive,radio_in_blackout_v396=nv_5.radio_in_blackout_v396,retries=nv_6.retries),NV418_barrier5_start_tx_v395_3(route_dist=nv_6.route_dist,route_expiry=nv_6.route_expiry,route_hop=nv_6.route_hop,route_mask=nv_6.route_mask,route_seq=nv_6.route_seq,route_xyz=nv_6.route_xyz,rx_corrupt=nv_6.rx_corrupt,rx_interf=nv_6.rx_interf,rx_interf_energy=nv_6.rx_interf_energy,rx_interf_inst=nv_6.rx_interf_inst,rx_interf_last_us=nv_6.rx_interf_last_us,rx_lock=nv_6.rx_lock,rx_lock_direct_ack=nv_6.rx_lock_direct_ack,rx_lock_dur_us=nv_6.rx_lock_dur_us,rx_rf_exposure_v383=nv_7.rx_rf_exposure_v383,rx_sig=nv_7.rx_sig,rx_sig_energy=nv_7.rx_sig_energy,source_attempt_count=nv_7.source_attempt_count),NV418_barrier5_start_tx_v395_4(source_attempt_expiry=nv_7.source_attempt_expiry,source_attempt_key=nv_7.source_attempt_key,source_listen_poll_due=nv_7.source_listen_poll_due,state=nv_7.state,stats_drop=nv_7.stats_drop,stats_retransmit_started_v393=nv_8.stats_retransmit_started_v393,stats_ttl=nv_8.stats_ttl,tx_pkt_id=nv_8.tx_pkt_id,tx_power_current=nv_8.tx_power_current),dims,e,t_min,tx_p,cca_th,noise_w,snr_th,ready_mask)
            if nv_4.overflow[e]!=wp.uint8(0):break
            for r in range(dims.n_radio):
                if nv_5.radio_alive[e,r]!=wp.uint8(0):
                    _arm_idle_v67(NV418_arm_idle_v67_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,deadline=nv_0.deadline,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_1.direct_ack_power_v392,dsdv_ctrl_arrival=nv_1.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_1.dsdv_ctrl_head,dsdv_ctrl_ids=nv_1.dsdv_ctrl_ids,dsdv_feed_poll_phase=nv_1.dsdv_feed_poll_phase,dsdv_purge_due=nv_1.dsdv_purge_due,frame_tx_power=nv_2.frame_tx_power,frozen=nv_2.frozen,gain=nv_2.gain,hello_pending=nv_3.hello_pending,now=nv_3.now,overflow=nv_4.overflow,pending_dst=nv_4.pending_dst,pending_entries=nv_4.pending_entries),NV418_arm_idle_v67_1(pending_expiry=nv_4.pending_expiry,pending_seq=nv_4.pending_seq,pending_valid=nv_4.pending_valid,q_arrival=nv_4.q_arrival,q_count=nv_5.q_count,q_dst=nv_5.q_dst,q_expiry=nv_5.q_expiry,q_order=nv_5.q_order,q_pid=nv_5.q_pid,q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type,q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,radio_alive=nv_5.radio_alive,radio_in_blackout_v396=nv_5.radio_in_blackout_v396,retries=nv_6.retries,route_expiry=nv_6.route_expiry),NV418_arm_idle_v67_2(route_hop=nv_6.route_hop,source_attempt_count=nv_7.source_attempt_count,source_attempt_expiry=nv_7.source_attempt_expiry,source_attempt_key=nv_7.source_attempt_key,source_listen_poll_due=nv_7.source_listen_poll_due,state=nv_7.state,stats_drop=nv_7.stats_drop,stats_ttl=nv_8.stats_ttl,wait_ack_deadline=nv_8.wait_ack_deadline),dims,e,r,t_min,tx_p,cca_th)
                    if nv_4.overflow[e]!=wp.uint8(0):break
            if nv_4.overflow[e]!=wp.uint8(0):break
        if completed==0 or nv_4.overflow[e]!=wp.uint8(0):
            if nv_4.overflow[e]==wp.uint8(0):
                nv_4.overflow[e]=wp.uint8(1)
            nv_1.event_count[e]=nv_1.event_count[e]+ev
            return
        else:
            if dims.route_mode == 2:
                _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=nv_0.active_slot,direct_ack_dst=nv_0.direct_ack_dst,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_1.direct_ack_power_v392,dsdv_ctrl_arrival=nv_1.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_1.dsdv_ctrl_head,dsdv_ctrl_ids=nv_1.dsdv_ctrl_ids,dsdv_purge_due=nv_1.dsdv_purge_due,frame_tx_power=nv_2.frame_tx_power,gain=nv_2.gain,hello_pending=nv_3.hello_pending,next_hop=nv_3.next_hop,now=nv_3.now,q_arrival=nv_4.q_arrival,q_count=nv_5.q_count),NV411_source_overlap_energy_v384_1(q_dst=nv_5.q_dst,q_expiry=nv_5.q_expiry,q_order=nv_5.q_order,q_type=nv_5.q_type,q_used=nv_5.q_used,radio_alive=nv_5.radio_alive,radio_in_blackout_v396=nv_5.radio_in_blackout_v396,retries=nv_6.retries,route_expiry=nv_6.route_expiry,route_hop=nv_6.route_hop,rx_decoded_airtime_us=nv_6.rx_decoded_airtime_us,rx_interf_energy=nv_6.rx_interf_energy,rx_interf_last_us=nv_6.rx_interf_last_us,rx_rf_exposure_v383=nv_7.rx_rf_exposure_v383,state=nv_7.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=nv_8.tx_union_airtime_us_v388,overflow=nv_4.overflow),dims,e,end_t,tx_p,cca_th,noise_w*snr_th)
            nv_3.now[e] = end_t
        for r in range(dims.n_radio):
            carry_us=_carry_airtime_v67(nv_0.active_slot,nv_0.deadline,nv_3.now,nv_5.q_entries,nv_5.q_type,nv_5.radio_alive,nv_7.state,dims,e,r)
            nv_8.tx_airtime[e,r]+=carry_us
            if int(nv_7.state[e,r])==ST_TX and nv_3.next_hop[e,r]>=0:
                active=int(nv_0.active_slot[e,r])
                if active>=0 and int(nv_5.q_type[e,r,active])==PKT_DATA:
                    nv_0.data_tx_airtime_us[e,r] += carry_us
                    if dims.data_power_control != 0:
                        nv_0.data_extra_energy_j[e,r] += (nv_2.frame_tx_power[e,r]-tx_p)*(dims.pa_slope * 1.0e-6)*float(carry_us)
            if int(nv_7.state[e,r]) == ST_TX and nv_3.next_hop[e,r] < 0:
                nv_3.hello_tx_airtime_us[e,r] += carry_us
                if dims.hello_power_control != 0:
                    nv_3.hello_extra_energy_j[e,r] += (nv_2.frame_tx_power[e,r]-tx_p) * (dims.pa_slope * 1.0e-6) * float(carry_us)
            apply_ack_carry_energy_v392(nv_0.ack_extra_energy_j_v392,nv_0.active_slot,nv_0.direct_ack_end,nv_1.direct_ack_power_v392,nv_2.frame_tx_power,nv_3.next_hop,nv_3.now,nv_5.q_type,nv_5.radio_alive,nv_7.state,dims,e,r,carry_us,tx_p,1.0)
            if dims.route_mode == 2:
                nv_8.tx_airtime[e,r] += _v316_direct_ack_airtime_carry(nv_0.direct_ack_end,nv_3.now,nv_5.radio_alive,dims,e,r)
        nv_1.event_count[e] = nv_1.event_count[e] + ev

    @wp.kernel
    def step_v422(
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
        _step_v422_lane(e, NV418_step_v67_lane_0(ack_dst=s.ack_dst,ack_extra_energy_j_v392=s.ack_extra_energy_j_v392,ack_origin_gen=s.ack_origin_gen,ack_pid=s.ack_pid,ack_power_setting_v392=s.ack_power_setting_v392,active_slot=s.active_slot,backoff_rem=s.backoff_rem,data_extra_energy_j=s.data_extra_energy_j,data_power_setting=s.data_power_setting,data_tx_airtime_us=s.data_tx_airtime_us,deadline=s.deadline,delivered_ack_ptr=s.delivered_ack_ptr,delivered_ack_seq=s.delivered_ack_seq,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,direct_ack_dst=s.direct_ack_dst,direct_ack_due=s.direct_ack_due,direct_ack_end=s.direct_ack_end),NV418_step_v67_lane_1(direct_ack_pid=s.direct_ack_pid,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_last_nh=s.dsdv_last_nh,dsdv_purge_due=s.dsdv_purge_due,dsdv_seen_ids=s.dsdv_seen_ids,dsdv_trigger_generated=s.dsdv_trigger_generated,dsdv_trigger_rebroadcast=s.dsdv_trigger_rebroadcast,dsdv_trigger_rx=s.dsdv_trigger_rx,event_count=s.event_count),NV418_step_v67_lane_2(frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_due=s.hello_due,hello_dv_dist=s.hello_dv_dist,hello_dv_hop=s.hello_dv_hop,hello_dv_mask=s.hello_dv_mask),NV418_step_v67_lane_3(hello_dv_seq=s.hello_dv_seq,hello_extra_energy_j=s.hello_extra_energy_j,hello_offer_pose=s.hello_offer_pose,hello_pending=s.hello_pending,hello_power_setting=s.hello_power_setting,hello_rng=s.hello_rng,hello_rx_at_us=s.hello_rx_at_us,hello_rx_pose=s.hello_rx_pose,hello_rx_xyz=s.hello_rx_xyz,hello_tx_airtime_us=s.hello_tx_airtime_us,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s,mission_epoch_us=s.mission_epoch_us,next_hop=s.next_hop,next_pid=s.next_pid,now=s.now),NV418_step_v67_lane_4(overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,pending_word0=s.pending_word0,q_arrival=s.q_arrival),NV418_step_v67_lane_5(q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,received_pid=s.received_pid),NV418_step_v67_lane_6(received_ptr=s.received_ptr,retries=s.retries,rng=s.rng,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz,rx_corrupt=s.rx_corrupt,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us),NV418_step_v67_lane_7(rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_bench_delivered=s.source_bench_delivered,source_bench_enabled=s.source_bench_enabled,source_direct_ack_last_sinr_db=s.source_direct_ack_last_sinr_db,source_direct_ack_phy_fail=s.source_direct_ack_phy_fail,source_direct_ack_phy_ok=s.source_direct_ack_phy_ok,source_listen_poll_due=s.source_listen_poll_due,state=s.state,stats_control_generated_v312=s.stats_control_generated_v312,stats_drop=s.stats_drop,stats_e2e=s.stats_e2e,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312),NV418_step_v67_lane_8(stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_loop=s.stats_loop,stats_mac_ack=s.stats_mac_ack,stats_peer=s.stats_peer,stats_retransmit_started_v393=s.stats_retransmit_started_v393,stats_retry=s.stats_retry,stats_ttl=s.stats_ttl,tx_airtime=s.tx_airtime,tx_arrival_next=s.tx_arrival_next,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,wait_ack_deadline=s.wait_ack_deadline,wait_ack_nh=s.wait_ack_nh,wait_ack_pid=s.wait_ack_pid), dims, dur_us, max_ev, tx_p, cca_th, noise_w, snr_th)

    @wp.kernel
    def step_v422_unfailed(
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
            _step_v422_lane(e, NV418_step_v67_lane_0(ack_dst=s.ack_dst,ack_extra_energy_j_v392=s.ack_extra_energy_j_v392,ack_origin_gen=s.ack_origin_gen,ack_pid=s.ack_pid,ack_power_setting_v392=s.ack_power_setting_v392,active_slot=s.active_slot,backoff_rem=s.backoff_rem,data_extra_energy_j=s.data_extra_energy_j,data_power_setting=s.data_power_setting,data_tx_airtime_us=s.data_tx_airtime_us,deadline=s.deadline,delivered_ack_ptr=s.delivered_ack_ptr,delivered_ack_seq=s.delivered_ack_seq,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,direct_ack_dst=s.direct_ack_dst,direct_ack_due=s.direct_ack_due,direct_ack_end=s.direct_ack_end),NV418_step_v67_lane_1(direct_ack_pid=s.direct_ack_pid,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_last_nh=s.dsdv_last_nh,dsdv_purge_due=s.dsdv_purge_due,dsdv_seen_ids=s.dsdv_seen_ids,dsdv_trigger_generated=s.dsdv_trigger_generated,dsdv_trigger_rebroadcast=s.dsdv_trigger_rebroadcast,dsdv_trigger_rx=s.dsdv_trigger_rx,event_count=s.event_count),NV418_step_v67_lane_2(frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_due=s.hello_due,hello_dv_dist=s.hello_dv_dist,hello_dv_hop=s.hello_dv_hop,hello_dv_mask=s.hello_dv_mask),NV418_step_v67_lane_3(hello_dv_seq=s.hello_dv_seq,hello_extra_energy_j=s.hello_extra_energy_j,hello_offer_pose=s.hello_offer_pose,hello_pending=s.hello_pending,hello_power_setting=s.hello_power_setting,hello_rng=s.hello_rng,hello_rx_at_us=s.hello_rx_at_us,hello_rx_pose=s.hello_rx_pose,hello_rx_xyz=s.hello_rx_xyz,hello_tx_airtime_us=s.hello_tx_airtime_us,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s,mission_epoch_us=s.mission_epoch_us,next_hop=s.next_hop,next_pid=s.next_pid,now=s.now),NV418_step_v67_lane_4(overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,pending_word0=s.pending_word0,q_arrival=s.q_arrival),NV418_step_v67_lane_5(q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,received_pid=s.received_pid),NV418_step_v67_lane_6(received_ptr=s.received_ptr,retries=s.retries,rng=s.rng,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz,rx_corrupt=s.rx_corrupt,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us),NV418_step_v67_lane_7(rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_bench_delivered=s.source_bench_delivered,source_bench_enabled=s.source_bench_enabled,source_direct_ack_last_sinr_db=s.source_direct_ack_last_sinr_db,source_direct_ack_phy_fail=s.source_direct_ack_phy_fail,source_direct_ack_phy_ok=s.source_direct_ack_phy_ok,source_listen_poll_due=s.source_listen_poll_due,state=s.state,stats_control_generated_v312=s.stats_control_generated_v312,stats_drop=s.stats_drop,stats_e2e=s.stats_e2e,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312),NV418_step_v67_lane_8(stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_loop=s.stats_loop,stats_mac_ack=s.stats_mac_ack,stats_peer=s.stats_peer,stats_retransmit_started_v393=s.stats_retransmit_started_v393,stats_retry=s.stats_retry,stats_ttl=s.stats_ttl,tx_airtime=s.tx_airtime,tx_arrival_next=s.tx_arrival_next,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,wait_ack_deadline=s.wait_ack_deadline,wait_ack_nh=s.wait_ack_nh,wait_ack_pid=s.wait_ack_pid), dims, dur_us, max_ev - used,
                           tx_p, cca_th, noise_w, snr_th)
