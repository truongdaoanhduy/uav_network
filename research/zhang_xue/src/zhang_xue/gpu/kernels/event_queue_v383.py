"""v6.7/v7.1 Parameterized Warp CSMA/CA Discrete-Event Step Kernel."""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.network_view_v418_v316_start_source_direct_ack import NV418_v316_start_source_direct_ack_0,NV418_v316_start_source_direct_ack_1,NV418_v316_start_source_direct_ack_2
    from zhang_xue.gpu.network_view_v418_arm_idle_v67 import NV418_arm_idle_v67_0,NV418_arm_idle_v67_1,NV418_arm_idle_v67_2
    from zhang_xue.gpu.network_view_v418_candidate_exponent_v395 import NV418_candidate_exponent_v395_0,NV418_candidate_exponent_v395_1
    from zhang_xue.gpu.network_view_v418_candidate_owner_pid_v395 import NV418_candidate_owner_pid_v395_0,NV418_candidate_owner_pid_v395_1
    from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
    from zhang_xue.gpu.network_view_v411_select_routable_slot_v67 import NV411_select_routable_slot_v67_0,NV411_select_routable_slot_v67_1
    from zhang_xue.gpu.network_view_v411_v316_finish_source_direct_ack import NV411_v316_finish_source_direct_ack_0,NV411_v316_finish_source_direct_ack_1,NV411_v316_finish_source_direct_ack_2
    from zhang_xue.gpu.network_view_v411_v319_dsdv_poll_waiting_list import NV411_v319_dsdv_poll_waiting_list_0,NV411_v319_dsdv_poll_waiting_list_1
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
    from .mac_storage_v383 import _drop_source_pending_v402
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

    @wp.func(inline=False)
    def _hello_first_v383(nb_active_slot: wp.array2d(dtype=wp.int16),nb_dsdv_ctrl_arrival: wp.array3d(dtype=wp.int32),nb_dsdv_ctrl_head: wp.array2d(dtype=wp.uint8),nb_hello_pending: wp.array2d(dtype=wp.uint8),nb_q_arrival: wp.array3d(dtype=wp.int32),nb_retries: wp.array2d(dtype=wp.uint8),dims:SimDimsV67,e:int,r:int,phys:int)->int:
        retry_owns=int(nb_retries[e,r])>0 and int(nb_active_slot[e,r])>=0
        head=int(nb_dsdv_ctrl_head[e,r])
        return int(nb_hello_pending[e,r]!=wp.uint8(0) and not retry_owns and
            (dims.route_mode!=2 or phys<0 or nb_dsdv_ctrl_arrival[e,r,head]<nb_q_arrival[e,r,phys]))

    @wp.func(inline=False)
    def _select_routable_slot_v67(
        nv_0: NV411_select_routable_slot_v67_0,nv_1: NV411_select_routable_slot_v67_1, dims: SimDimsV67, e: int, r: int, t_min: int,
    ) -> int:
        """Prune expired packets, prefer PKT_E2E_ACK, and keep unroutable packets (store-carry-forward)."""
        pos = int(0)
        while pos < int(nv_0.q_count[e, r]):
            phys = int(nv_0.q_order[e, r, pos])
            # Pinned Dsdv.check_waiting_list uses strict `now > expiry`.
            # Do not delete a source DSDV packet at the exact deadline;
            # it can be admitted to MAC when a route appears on that tick.
            expired=(nv_0.q_expiry[e,r,phys]<t_min or
                     (nv_0.q_expiry[e,r,phys]==t_min and
                      (dims.route_mode!=2 or nv_0.q_expiry[e,r,phys+dims.q_cap]==0)))
            exhausted=(not expired and dims.route_mode==2 and
                       _source_attempts_used_v395(nv_0.overflow,nv_1.q_seq,nv_1.q_src,nv_1.q_type,nv_1.q_upstream_ttl,nv_1.source_attempt_count,nv_1.source_attempt_expiry,nv_1.source_attempt_key,dims,e,r,phys,t_min)>=dims.max_retx)
            if expired or exhausted:
                if phys==int(nv_0.active_slot[e,r]) or (
                    nv_0.frozen[e,r]!=wp.uint8(0) and
                    nv_0.backoff_rem[e,r+dims.n_radio]==int(nv_1.q_pid[e,r,phys])):
                    if phys==int(nv_0.active_slot[e,r]):
                        nv_0.active_slot[e,r]=wp.int16(-1)
                        nv_1.retries[e,r]=wp.uint8(0)
                    nv_0.frozen[e,r]=wp.uint8(0)
                    nv_0.backoff_rem[e,r]=0
                    nv_0.backoff_rem[e,r+dims.n_radio]=0
                _drop_source_pending_v402(nv_0.now,nv_0.pending_dst,nv_0.pending_entries,nv_0.pending_expiry,nv_0.pending_seq,nv_0.pending_valid,nv_0.q_dst,nv_1.q_seq,nv_1.q_src,nv_1.q_type,nv_1.q_upstream_ttl,dims,e,r,phys)
                _qpop_pos_v67(nv_0.q_count,nv_0.q_order,nv_1.q_used, e, r, pos)
                if expired:
                    wp.atomic_add(nv_1.stats_ttl,e,1)
                else:
                    wp.atomic_add(nv_1.stats_drop,e,1)
            else:
                pos = pos + 1
        cnt = int(nv_0.q_count[e, r])
        # IEEE 802.11 MAC retransmission is of the SAME frame, not a fresh
        # application queue selection. Until ACK, expiry or retry exhaustion,
        # active_slot owns the retransmit even if a higher-priority E2E ACK
        # arrives meanwhile. This also prevents sharing one CW/retry count
        # across two different packets.
        active = int(nv_0.active_slot[e, r])
        if int(nv_1.retries[e, r]) > 0 and active >= 0:
            for p in range(cnt):
                phys = int(nv_0.q_order[e, r, p])
                if phys == active:
                    dst = int(nv_0.q_dst[e, r, phys])
                    if nv_1.route_expiry[e, r, dst] > t_min and int(nv_1.route_hop[e, r, dst]) >= 0:
                        return active
                    # The old route vanished: stop this MAC retry but keep
                    # the DATA packet in the store-carry-forward queue.
                    # Otherwise HELLO discovery is starved indefinitely.
                    break
            nv_0.active_slot[e, r] = wp.int16(-1)
            nv_1.retries[e, r] = wp.uint8(0)
            nv_0.frozen[e, r] = wp.uint8(0)
            nv_0.backoff_rem[e, r] = 0
            nv_0.backoff_rem[e,r+dims.n_radio]=0
        best_pos = int(-1)
        for p in range(cnt):
            phys = int(nv_0.q_order[e, r, p])
            if dims.route_mode == 2 and dims.neighbor82_v377 == 0 and nv_0.q_expiry[e,r,phys+dims.q_cap] != 0:
                # Already in source DSDV waiting_list, do NOT start DATA
                # simply because a route becomes available mid-poll cycle.
                continue
            dst = int(nv_0.q_dst[e, r, phys])
            nh = int(nv_1.route_hop[e, r, dst]) if nv_1.route_expiry[e, r, dst] > t_min else -1
            if nh < 0:
                if dims.route_mode == 2 and dims.neighbor82_v377 == 0:
                    nv_0.q_expiry[e,r,phys+dims.q_cap] = nv_0.dsdv_purge_due[e,r+dims.n_radio]
                continue
            if int(nv_1.q_type[e, r, phys]) == PKT_E2E_ACK:
                _promote_pos_v67(nv_0.q_order, e, r, p)
                return phys
            if best_pos < 0:
                best_pos = p
        if best_pos >= 0:
            phys = int(nv_0.q_order[e, r, best_pos])
            _promote_pos_v67(nv_0.q_order, e, r, best_pos)
            return phys
        return -1

    @wp.func(inline=False)
    def _v319_dsdv_poll_waiting_list(nv_0: NV411_v319_dsdv_poll_waiting_list_0,nv_1: NV411_v319_dsdv_poll_waiting_list_1, dims: SimDimsV67, e: int, r: int, t: int):
        """Source Dsdv.check_waiting_list every 0.6s independently of MAC.

        A packet is held even if DSDV learns a route between timer ticks.
        Its expiry and next-hop are checked at the tick, consistent with
        routing/dsdv/dsdv.py::check_waiting_list. The bounded FIFO remains a
        declared GPU capacity limitation vs Python unbounded waiting_list.
        """
        p = int(0)
        while p < int(nv_0.q_count[e,r]):
            phys = int(nv_0.q_order[e,r,p])
            waiting_due = nv_0.q_expiry[e,r,phys+dims.q_cap]
            if waiting_due == 0:
                p += 1
                continue
            # Source DSDV waiting list discards only after, not at, expiry.
            if nv_0.q_expiry[e,r,phys] < t:
                _drop_source_pending_v402(nv_0.now,nv_0.pending_dst,nv_0.pending_entries,nv_0.pending_expiry,nv_0.pending_seq,nv_0.pending_valid,nv_0.q_dst,nv_0.q_seq,nv_0.q_src,nv_0.q_type,nv_0.q_upstream_ttl,dims,e,r,phys)
                _qpop_pos_v67(nv_0.q_count,nv_0.q_order,nv_1.q_used,e,r,p)
                wp.atomic_add(nv_1.stats_ttl,e,1)
                continue
            dst = int(nv_0.q_dst[e,r,phys])
            nh = int(nv_1.route_hop[e,r,dst]) if nv_1.route_expiry[e,r,dst] > t else -1
            if nh >= 0:
                # DSDV waiting_list moves the DATA back into the transmitting
                # queue at this polling instant. Its FIFO admission is NEW;
                # an already queued HELLO must not be overtaken.
                nv_0.q_arrival[e,r,phys] = nv_1.tx_arrival_next[e,r]
                nv_1.tx_arrival_next[e,r] += 1
                nv_0.q_expiry[e,r,phys+dims.q_cap] = 0
                # Moving from waiting_list back to transmitting_queue must
                # put the packet AFTER already queued DATA. Rearrange queue
                # order as well as the cross-type arrival ticket, otherwise
                # DATA admitted during route discovery gets overtaken.
                tail = int(nv_0.q_count[e,r]) - 1
                for j in range(p,tail):
                    nv_0.q_order[e,r,j] = nv_0.q_order[e,r,j+1]
                nv_0.q_order[e,r,tail] = wp.uint8(phys)
                # Do not advance p: next waiting entry shifted into p.
                # This terminates because returned packet now has tag==0.
                continue
            else:
                nv_0.q_expiry[e,r,phys+dims.q_cap] = t + DSDV_WAITING_POLL_US
            p += 1

    @wp.func(inline=False)
    def _candidate_owner_pid_v395(nv_0: NV418_candidate_owner_pid_v395_0,nv_1: NV418_candidate_owner_pid_v395_1,dims:SimDimsV67,e:int,r:int,t:int)->int:
        phys=_select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,dsdv_purge_due=nv_0.dsdv_purge_due,frozen=nv_0.frozen,now=nv_0.now,overflow=nv_0.overflow,pending_dst=nv_0.pending_dst,pending_entries=nv_0.pending_entries,pending_expiry=nv_0.pending_expiry,pending_seq=nv_0.pending_seq,pending_valid=nv_0.pending_valid,q_count=nv_0.q_count,q_dst=nv_0.q_dst,q_expiry=nv_0.q_expiry,q_order=nv_1.q_order),NV411_select_routable_slot_v67_1(q_pid=nv_1.q_pid,q_seq=nv_1.q_seq,q_src=nv_1.q_src,q_type=nv_1.q_type,q_upstream_ttl=nv_1.q_upstream_ttl,q_used=nv_1.q_used,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_1.route_hop,source_attempt_count=nv_1.source_attempt_count,source_attempt_expiry=nv_1.source_attempt_expiry,source_attempt_key=nv_1.source_attempt_key,stats_drop=nv_1.stats_drop,stats_ttl=nv_1.stats_ttl),dims,e,r,t) if int(nv_0.q_count[e,r])>0 else -1
        if _hello_first_v383(nv_0.active_slot,nv_0.dsdv_ctrl_arrival,nv_0.dsdv_ctrl_head,nv_0.hello_pending,nv_0.q_arrival,nv_1.retries,dims,e,r,phys)!=0:
            return -1
        if phys>=0:
            pid=int(nv_1.q_pid[e,r,phys])
            return pid if pid!=0 else -2
        return 0

    @wp.func(inline=False)
    def _candidate_exponent_v395(nv_0: NV418_candidate_exponent_v395_0,nv_1: NV418_candidate_exponent_v395_1,dims:SimDimsV67,e:int,r:int,t:int)->int:
        phys=_select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,dsdv_purge_due=nv_0.dsdv_purge_due,frozen=nv_0.frozen,now=nv_0.now,overflow=nv_0.overflow,pending_dst=nv_0.pending_dst,pending_entries=nv_0.pending_entries,pending_expiry=nv_0.pending_expiry,pending_seq=nv_0.pending_seq,pending_valid=nv_0.pending_valid,q_count=nv_0.q_count,q_dst=nv_0.q_dst,q_expiry=nv_0.q_expiry,q_order=nv_1.q_order),NV411_select_routable_slot_v67_1(q_pid=nv_1.q_pid,q_seq=nv_1.q_seq,q_src=nv_1.q_src,q_type=nv_1.q_type,q_upstream_ttl=nv_1.q_upstream_ttl,q_used=nv_1.q_used,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_1.route_hop,source_attempt_count=nv_1.source_attempt_count,source_attempt_expiry=nv_1.source_attempt_expiry,source_attempt_key=nv_1.source_attempt_key,stats_drop=nv_1.stats_drop,stats_ttl=nv_1.stats_ttl),dims,e,r,t) if int(nv_0.q_count[e,r])>0 else -1
        if _hello_first_v383(nv_0.active_slot,nv_0.dsdv_ctrl_arrival,nv_0.dsdv_ctrl_head,nv_0.hello_pending,nv_0.q_arrival,nv_1.retries,dims,e,r,phys)!=0 or phys<0:return 0
        exponent=int(nv_1.retries[e,r]) if phys==int(nv_0.active_slot[e,r]) else 0
        if dims.route_mode==2 and (
                int(nv_1.q_type[e,r,phys])==PKT_DATA or
                (dims.neighbor82_v377!=0 and int(nv_1.q_type[e,r,phys])==PKT_E2E_ACK)):
            return wp.max(exponent,_source_attempts_used_v395(nv_0.overflow,nv_1.q_seq,nv_1.q_src,nv_1.q_type,nv_1.q_upstream_ttl,nv_1.source_attempt_count,nv_1.source_attempt_expiry,nv_1.source_attempt_key,dims,e,r,phys,t))
        return exponent

    @wp.func(inline=False)
    def _arm_idle_v67(
        nv_0: NV418_arm_idle_v67_0,nv_1: NV418_arm_idle_v67_1,nv_2: NV418_arm_idle_v67_2, dims: SimDimsV67, e: int, r: int,
        t: int, tx_p: float, cca_th: float,
    ):
        if nv_1.radio_alive[e, r] == wp.uint8(0) or int(nv_2.state[e, r]) != ST_IDLE:
            return
        if dims.neighbor82_v377!=0 and nv_1.radio_in_blackout_v396[e,r]!=wp.uint8(0):
            return  # suspended; do not pop DATA or turn queued HELLO into CSMA TX
        # V307: preserve stop-and-wait while allowing the radio to RX and send short ACKs.
        if dims.decouple_wait_ack != 0 and nv_2.wait_ack_deadline[e, r] != NEVER_US:
            return
        if dims.route_mode == 2 and nv_2.source_listen_poll_due[e,r + dims.n_radio] != NEVER_US:
            return
        retry_owns_slot = int(nv_1.retries[e, r]) > 0 and int(nv_0.active_slot[e, r]) >= 0
        has_work = 0 if retry_owns_slot else (1 if nv_0.hello_pending[e, r] != wp.uint8(0) else 0)
        if has_work == 0 and int(nv_1.q_count[e, r]) > 0:
            if _select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,dsdv_purge_due=nv_0.dsdv_purge_due,frozen=nv_0.frozen,now=nv_0.now,overflow=nv_0.overflow,pending_dst=nv_0.pending_dst,pending_entries=nv_0.pending_entries,pending_expiry=nv_1.pending_expiry,pending_seq=nv_1.pending_seq,pending_valid=nv_1.pending_valid,q_count=nv_1.q_count,q_dst=nv_1.q_dst,q_expiry=nv_1.q_expiry,q_order=nv_1.q_order),NV411_select_routable_slot_v67_1(q_pid=nv_1.q_pid,q_seq=nv_1.q_seq,q_src=nv_1.q_src,q_type=nv_1.q_type,q_upstream_ttl=nv_1.q_upstream_ttl,q_used=nv_1.q_used,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,source_attempt_count=nv_2.source_attempt_count,source_attempt_expiry=nv_2.source_attempt_expiry,source_attempt_key=nv_2.source_attempt_key,stats_drop=nv_2.stats_drop,stats_ttl=nv_2.stats_ttl), dims, e, r, t) >= 0:
                has_work = 1
            elif nv_0.hello_pending[e, r] != wp.uint8(0) and int(nv_1.retries[e, r]) == 0:
                # _select_routable_slot may just have released a stale retry;
                # schedule the pending HELLO needed to rediscover a route.
                has_work = 1
        if has_work != 0:
            busy = _busy_v67(NV411_busy_v67_0(active_slot=nv_0.active_slot,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,gain=nv_0.gain,hello_pending=nv_0.hello_pending,now=nv_0.now,q_arrival=nv_1.q_arrival,q_count=nv_1.q_count,q_dst=nv_1.q_dst,q_expiry=nv_1.q_expiry),NV411_busy_v67_1(q_order=nv_1.q_order,q_type=nv_1.q_type,q_used=nv_1.q_used,radio_alive=nv_1.radio_alive,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,state=nv_2.state), dims, e, r, tx_p, cca_th)
            owner_pid=_candidate_owner_pid_v395(NV418_candidate_owner_pid_v395_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_purge_due=nv_0.dsdv_purge_due,frozen=nv_0.frozen,hello_pending=nv_0.hello_pending,now=nv_0.now,overflow=nv_0.overflow,pending_dst=nv_0.pending_dst,pending_entries=nv_0.pending_entries,pending_expiry=nv_1.pending_expiry,pending_seq=nv_1.pending_seq,pending_valid=nv_1.pending_valid,q_arrival=nv_1.q_arrival,q_count=nv_1.q_count,q_dst=nv_1.q_dst,q_expiry=nv_1.q_expiry),NV418_candidate_owner_pid_v395_1(q_order=nv_1.q_order,q_pid=nv_1.q_pid,q_seq=nv_1.q_seq,q_src=nv_1.q_src,q_type=nv_1.q_type,q_upstream_ttl=nv_1.q_upstream_ttl,q_used=nv_1.q_used,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,source_attempt_count=nv_2.source_attempt_count,source_attempt_expiry=nv_2.source_attempt_expiry,source_attempt_key=nv_2.source_attempt_key,stats_drop=nv_2.stats_drop,stats_ttl=nv_2.stats_ttl),dims,e,r,t)
            if nv_0.overflow[e]!=wp.uint8(0):return
            admitted=(owner_pid!=0 and nv_0.backoff_rem[e,r+dims.n_radio]==owner_pid)
            same_owner=(nv_0.frozen[e,r]!=wp.uint8(0) and admitted)
            feed_delay=int(0)
            if dims.route_mode==2 and int(nv_1.retries[e,r])==0 and not admitted:
                phase = int(nv_0.dsdv_feed_poll_phase[e,r])
                feed_delay = (phase - (t % DSDV_FEED_POLL_US) + DSDV_FEED_POLL_US) % DSDV_FEED_POLL_US
                if feed_delay == 0:feed_delay = DSDV_FEED_POLL_US
            if feed_delay > 0:
                # feed_packet admits the frame before mac_send begins CCA.
                # Do not listen or enter DIFS during this admission delay.
                nv_0.backoff_rem[e,r+dims.n_radio]=owner_pid
                nv_2.source_listen_poll_due[e,r+dims.n_radio]=t+feed_delay
                return
            if busy!=0:
                if dims.route_mode==2:
                    # Admit on feed_packet's grid, then wait_idle_channel's
                    # SLOT_DURATION grid. Freeing the channel is not a poll.
                    nv_0.backoff_rem[e,r+dims.n_radio]=owner_pid
                    delay=dims.slot_us if admitted else feed_delay
                    nv_2.source_listen_poll_due[e,r+dims.n_radio]=t+delay
                return
            nv_2.state[e,r]=wp.int8(ST_DIFS)
            if not same_owner:
                nv_0.frozen[e,r]=wp.uint8(0)
                nv_0.backoff_rem[e,r]=0
            # The owner remains admitted through an interrupted DIFS;
            # a frozen zero backoff is valid and must not consume new RNG.
            nv_0.backoff_rem[e,r+dims.n_radio]=owner_pid
            nv_0.deadline[e,r]=t+feed_delay+dims.difs_us

    @wp.func(inline=False)
    def _frame_airtime_v67(nb_active_slot: wp.array2d(dtype=wp.int16),nb_q_entries: wp.array3d(dtype=wp.uint8),nb_q_type: wp.array3d(dtype=wp.uint8),nb_state: wp.array2d(dtype=wp.int8), dims: SimDimsV67, e: int, tx: int) -> int:
        if int(nb_state[e, tx]) == ST_TX_ACK:
            return TX_MAC_ACK_US
        slot = int(nb_active_slot[e, tx])
        if slot < 0:
            return NEIGHBOR82_TX_US if dims.neighbor82_v377 != 0 else (HELLO_V89_TX_US if dims.enable_peer_telemetry != 0 else UPSTREAM_HELLO_US)
        if int(nb_q_type[e, tx, slot]) == PKT_E2E_ACK:
            return E2E_ACK_FRAME_US
        return dims.data_header_us + 32 * int(nb_q_entries[e, tx, slot])

    @wp.func(inline=False)
    def _carry_airtime_v67(nb_active_slot: wp.array2d(dtype=wp.int16),nb_deadline: wp.array2d(dtype=wp.int32),nb_now: wp.array(dtype=wp.int32),nb_q_entries: wp.array3d(dtype=wp.uint8),nb_q_type: wp.array3d(dtype=wp.uint8),nb_radio_alive: wp.array2d(dtype=wp.uint8),nb_state: wp.array2d(dtype=wp.int8), dims: SimDimsV67, e: int, r: int) -> int:
        if nb_radio_alive[e, r] != wp.uint8(0):
            st = int(nb_state[e, r])
            if st == ST_TX or st == ST_TX_ACK:
                duration = _frame_airtime_v67(nb_active_slot,nb_q_entries,nb_q_type,nb_state, dims, e, r)
                return wp.clamp(duration - (nb_deadline[e, r] - nb_now[e]), 0, duration)
        return 0

    @wp.func(inline=False)
    def _v316_direct_ack_airtime_carry(nb_direct_ack_end: wp.array2d(dtype=wp.int32),nb_now: wp.array(dtype=wp.int32),nb_radio_alive: wp.array2d(dtype=wp.uint8), dims: SimDimsV67, e: int, r: int) -> int:
        """All source direct PHY ACK airtime sidecars billed independently."""
        if nb_radio_alive[e,r] == wp.uint8(0):
            return 0
        billed = int(0)
        for k in range(SOURCE_PHY_ACK_CAP):
            index = r + k*dims.n_radio
            end = nb_direct_ack_end[e,index]
            if end != NEVER_US:
                start = end - TX_MAC_ACK_US
                billed += wp.clamp(nb_now[e]-start,0,TX_MAC_ACK_US)
        return billed

    @wp.func(inline=False)
    def _v316_start_source_direct_ack(
        nv_0: NV418_v316_start_source_direct_ack_0,nv_1: NV418_v316_start_source_direct_ack_1,nv_2: NV418_v316_start_source_direct_ack_2, dims: SimDimsV67, e: int, tx: int, ack_slot: int,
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
                if int(nv_1.rx_lock[e, rx]) >= 0:
                    _flush_rx_interf_v307(nv_1.rx_interf_energy,nv_1.rx_interf_inst,nv_1.rx_interf_last_us,nv_2.rx_sig,nv_2.rx_sig_energy,e,rx,nv_0.now[e])
        ack_index=tx+ack_slot*dims.n_radio
        nv_0.direct_ack_due[e,ack_index] = NEVER_US
        nv_0.direct_ack_end[e,ack_index] = nv_0.now[e]+TX_MAC_ACK_US
        nv_0.direct_ack_power_v392[e,ack_index] = ack_tx_w_v392(nv_0.ack_power_setting_v392,dims,e,tx,tx_p)
        if dims.route_mode == 2:
            for other_rx in range(dims.n_radio):
                if ack_slot == 0:
                    idx=dims.n_radio+(2*tx+1)*dims.n_radio+other_rx
                else:
                    idx=dims.n_radio+2*dims.n_radio*dims.n_radio+((ack_slot-1)*dims.n_radio+tx)*dims.n_radio+other_rx
                nv_1.rx_interf_energy[e,idx]=0.0
                nv_2.rx_rf_exposure_v383[e,idx]=0.0
        rx = int(nv_0.direct_ack_dst[e,ack_index])
        if dims.route_mode != 2 and rx >= 0 and rx != tx and nv_1.radio_alive[e, rx] != wp.uint8(0):
            p_rx = nv_0.direct_ack_power_v392[e,ack_index] * nv_0.gain[e, tx, rx]
            rx_lock_th = cca_th if dims.rx_lock_on_cca != 0 else noise_w * snr_th
            if (int(nv_1.rx_lock[e, rx]) < 0 and
                int(nv_2.state[e, rx]) != ST_TX and int(nv_2.state[e, rx]) != ST_TX_ACK and
                p_rx >= rx_lock_th):
                nv_1.rx_lock[e, rx] = wp.int8(tx)
                nv_1.rx_lock_direct_ack[e, rx] = wp.uint8(1)
                nv_1.rx_corrupt[e, rx] = wp.uint8(0)
                nv_2.rx_sig[e, rx] = p_rx
                nv_1.rx_interf[e, rx] = _sum_interf_v67(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_0.dsdv_purge_due,nv_0.frame_tx_power,nv_0.gain,nv_0.now,nv_1.radio_alive,nv_1.rx_lock_direct_ack,nv_2.state,dims,e,rx,tx,tx_p)
                if dims.overlap_weighted_sinr_optin != 0:
                    nv_1.rx_lock_dur_us[e, rx] = TX_MAC_ACK_US
                    nv_1.rx_interf_last_us[e, rx] = nv_0.now[e]
                    nv_1.rx_interf_energy[e, rx] = 0.0
                    nv_2.rx_sig_energy[e, rx] = 0.0
        # Source direct PHY ACK has no channel_states request: existing
        # CsmaCa.listen() probes may observe it at THIS timestamp.
        for listener in range(dims.n_radio):
            if listener == tx or nv_1.radio_alive[e,listener] == wp.uint8(0):
                continue
            if (ready_mask & (wp.uint32(1)<<wp.uint32(listener)))!=wp.uint32(0):
                continue
            rst = int(nv_2.state[e,listener])
            if (rst == ST_DIFS or rst == ST_BACKOFF) and _busy_v67(
                NV411_busy_v67_0(active_slot=nv_0.active_slot,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,gain=nv_0.gain,hello_pending=nv_0.hello_pending,now=nv_0.now,q_arrival=nv_0.q_arrival,q_count=nv_1.q_count,q_dst=nv_1.q_dst,q_expiry=nv_1.q_expiry),NV411_busy_v67_1(q_order=nv_1.q_order,q_type=nv_1.q_type,q_used=nv_1.q_used,radio_alive=nv_1.radio_alive,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_1.route_hop,state=nv_2.state),dims,e,listener,tx_p,cca_th
            ) != 0:
                if dims.route_mode==2:
                    due=nv_0.now[e]+1
                    if due<nv_2.source_listen_poll_due[e,listener]:
                        nv_2.source_listen_poll_due[e,listener]=due
                else:
                    if rst == ST_BACKOFF:
                        rem = nv_0.deadline[e,listener] - nv_0.now[e]
                        nv_0.backoff_rem[e,listener] = rem if rem > 0 else 0
                        nv_0.frozen[e,listener] = wp.uint8(1)
                    nv_2.state[e,listener] = wp.int8(ST_IDLE)
                    nv_0.deadline[e,listener] = NEVER_US
        if dims.overlap_weighted_sinr_optin != 0:
            _refresh_interf_v307(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_0.dsdv_purge_due,nv_0.frame_tx_power,nv_0.gain,nv_0.now,nv_1.radio_alive,nv_1.rx_interf_inst,nv_1.rx_lock,nv_1.rx_lock_direct_ack,nv_2.state,dims,e,tx_p)

    @wp.func(inline=False)
    def _v316_finish_source_direct_ack(
        nv_0: NV411_v316_finish_source_direct_ack_0,nv_1: NV411_v316_finish_source_direct_ack_1,nv_2: NV411_v316_finish_source_direct_ack_2, dims: SimDimsV67, e: int, tx: int, ack_slot: int,
        noise_w: float, snr_th: float,
    ):
        """Deliver source network-layer ACK when its independent PHY completes."""
        if dims.overlap_weighted_sinr_optin != 0:
            for rx in range(dims.n_radio):
                if int(nv_1.rx_lock[e, rx]) >= 0:
                    _flush_rx_interf_v307(nv_1.rx_interf_energy,nv_1.rx_interf_inst,nv_1.rx_interf_last_us,nv_1.rx_sig,nv_1.rx_sig_energy,e,rx,nv_0.now[e])
        nv_2.tx_airtime[e,tx] += TX_MAC_ACK_US
        if dims.ack_power_control_v392 != 0:
            ai=tx+ack_slot*dims.n_radio
            nv_0.ack_extra_energy_j_v392[e,tx] += (
                nv_0.direct_ack_power_v392[e,ai]-nv_2.tx_power_current[e]
            )*(dims.pa_slope * 1.0e-6)*float(TX_MAC_ACK_US)
        ack_index = tx + ack_slot*dims.n_radio
        nv_0.direct_ack_end[e,ack_index] = NEVER_US
        rx = int(nv_0.direct_ack_dst[e,ack_index])
        if rx >= 0 and (dims.route_mode == 2 or (int(nv_1.rx_lock[e, rx]) == tx and nv_1.rx_lock_direct_ack[e, rx] != wp.uint8(0))):
            sinr = nv_1.rx_sig[e, rx] / (noise_w + nv_1.rx_interf[e, rx])
            if dims.route_mode == 2:
                sinr = _source_frame_sinr_v319(nv_1.radio_alive,nv_1.rx_interf_energy,nv_1.rx_rf_exposure_v383,dims,e,tx,rx,1+ack_slot,TX_MAC_ACK_US,noise_w,nv_0.gain,nv_0.frame_tx_power,nv_0.direct_ack_power_v392,nv_2.state,nv_2.tx_power_current[e])
            elif dims.overlap_weighted_sinr_optin != 0:
                duration = wp.max(1.0, float(nv_1.rx_lock_dur_us[e, rx]))
                sinr = nv_1.rx_sig_energy[e, rx] / (noise_w * duration + nv_1.rx_interf_energy[e, rx])
            ok = ((dims.route_mode == 2 or nv_1.rx_corrupt[e, rx] == wp.uint8(0)) and
                sinr >= snr_th and nv_0.gain[e, tx, rx] > 0.0)
            nv_2.source_direct_ack_last_sinr_db[e,rx] = (
                4.3429448190325175 * wp.log(sinr) if sinr > 0.0 else -200.0
            )
            if ok:
                wp.atomic_add(nv_2.source_direct_ack_phy_ok,e,1)
            else:
                wp.atomic_add(nv_2.source_direct_ack_phy_fail,e,1)
            nv_1.rx_lock[e, rx] = wp.int8(-1)
            nv_1.rx_lock_direct_ack[e, rx] = wp.uint8(0)
            nv_1.rx_corrupt[e, rx] = wp.uint8(0)
            if dims.overlap_weighted_sinr_optin != 0:
                nv_1.rx_lock_dur_us[e,rx] = 0
                nv_1.rx_interf_energy[e,rx] = 0.0
                nv_1.rx_sig_energy[e,rx] = 0.0
                nv_1.rx_interf_inst[e,rx] = 0.0
            ack_match = int(0)
            if dims.decouple_wait_ack != 0:
                if nv_2.wait_ack_deadline[e, rx] != NEVER_US and (
                    int(nv_2.wait_ack_pid[e, rx]) == int(nv_0.direct_ack_pid[e, ack_index])
                ):
                    ack_match = 1
            elif int(nv_2.state[e, rx]) == ST_WAIT_ACK and (
                int(nv_2.tx_pkt_id[e, rx]) == int(nv_0.direct_ack_pid[e, ack_index])
            ):
                ack_match = 1
            if dims.radio_listen_energy != 0 and dims.route_mode != 2 and ok:
                nv_1.rx_decoded_airtime_us[e,rx] += TX_MAC_ACK_US
            if ok and ack_match != 0:
                if dims.decouple_wait_ack != 0:
                    nv_2.wait_ack_deadline[e, rx] = NEVER_US
                    nv_2.wait_ack_pid[e, rx] = -1
                    nv_2.wait_ack_nh[e, rx] = wp.int8(-1)
                    nv_0.frozen[e, rx] = wp.uint8(0)
                    nv_0.backoff_rem[e, rx] = 0
                    nv_0.backoff_rem[e, rx + dims.n_radio] = 0
                else:
                    nv_2.state[e, rx] = wp.int8(ST_IDLE)
                    nv_0.deadline[e, rx] = NEVER_US
                nv_1.retries[e, rx] = wp.uint8(0)
                slot = int(nv_0.active_slot[e, rx])
                if slot >= 0:
                    for pos in range(int(nv_0.q_count[e, rx])):
                        if int(nv_0.q_order[e, rx, pos]) == slot:
                            _qpop_pos_v67(nv_0.q_count,nv_0.q_order,nv_1.q_used,e,rx,pos)
                            break
                nv_0.active_slot[e, rx] = wp.int16(-1)
                wp.atomic_add(nv_2.stats_mac_ack,e,1)
        nv_0.direct_ack_dst[e,ack_index] = wp.int8(-1)
        nv_0.direct_ack_pid[e,ack_index] = -1
        if dims.overlap_weighted_sinr_optin != 0:
            _refresh_interf_v307(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_0.dsdv_purge_due,nv_0.frame_tx_power,nv_0.gain,nv_0.now,nv_1.radio_alive,nv_1.rx_interf_inst,nv_1.rx_lock,nv_1.rx_lock_direct_ack,nv_2.state,dims,e,nv_2.tx_power_current[e])

    @wp.func(inline=False)
    def _v324_enqueue_source_phy_ack(
        nb_direct_ack_dst: wp.array2d(dtype=wp.int8),nb_direct_ack_due: wp.array2d(dtype=wp.int32),nb_direct_ack_end: wp.array2d(dtype=wp.int32),nb_direct_ack_pid: wp.array2d(dtype=wp.int32),nb_dsdv_purge_due: wp.array2d(dtype=wp.int32),nb_now: wp.array(dtype=wp.int32),nb_overflow: wp.array(dtype=wp.uint8), dims: SimDimsV67,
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
            if nb_direct_ack_due[e,i] == NEVER_US and nb_direct_ack_end[e,i] == NEVER_US:
                nb_direct_ack_due[e,i] = nb_now[e] + dims.sifs_us
                nb_direct_ack_dst[e,i] = wp.int8(transmitter)
                nb_direct_ack_pid[e,i] = pid
                channel_index = receiver + (3 if slot == 0 else 4+slot)*dims.n_radio
                nb_dsdv_purge_due[e,channel_index] = channel_id
                return slot
        nb_overflow[e] = wp.uint8(4)
        return -1

