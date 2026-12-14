"""D4-02: event-phase barriers for same-timestamp PHY/ACK/MAC ordering.

No host readback; deterministic per-world Warp kernel, with caller-controlled
radio mask and shared event budget. Production still uses Neighbor82 route mode.
"""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
    from zhang_xue.gpu.network_view_v411_handle_ack_timeout_v395 import NV411_handle_ack_timeout_v395_0,NV411_handle_ack_timeout_v395_1,NV411_handle_ack_timeout_v395_2
    from zhang_xue.gpu.network_view_v411_select_routable_slot_v67 import NV411_select_routable_slot_v67_0,NV411_select_routable_slot_v67_1
    from zhang_xue.gpu.network_view_v411_v312_hello_due import NV411_v312_hello_due_0,NV411_v312_hello_due_1
    from zhang_xue.gpu.network_view_v411_v315_purge_dsdv import NV411_v315_purge_dsdv_0,NV411_v315_purge_dsdv_1
    from zhang_xue.gpu.network_view_v411_v316_finish_source_direct_ack import NV411_v316_finish_source_direct_ack_0,NV411_v316_finish_source_direct_ack_1,NV411_v316_finish_source_direct_ack_2
    from zhang_xue.gpu.network_view_v411_v319_dsdv_poll_waiting_list import NV411_v319_dsdv_poll_waiting_list_0,NV411_v319_dsdv_poll_waiting_list_1
    from .blackout_ack_wait_v399 import suspend_ack_wait_v399
    from zhang_xue.gpu.state_v67 import (
        wp, NetworkBuffersV67,SimDimsV67, ST_TX,ST_TX_ACK,ST_DIFS,ST_BACKOFF,
        ST_IDLE,ST_WAIT_ACK,ST_SIFS,NEVER_US,PKT_DATA,PKT_E2E_ACK,
        UPSTREAM_HELLO_US,HELLO_V89_TX_US,NEIGHBOR82_TX_US,
        E2E_ACK_FRAME_US,TX_MAC_ACK_US,HELLO_INT_US,
        HELLO_JITTER_MIN_US,HELLO_JITTER_MAX_US,DSDV_PURGE_US,
        DSDV_WAITING_POLL_US,DSDV_CTRL_CAP,SOURCE_PHY_ACK_CAP,
    )
    from .mac_v67 import (_busy_v67,_start_v67,_qpop_pos_v67)
    from .mac_storage_v383 import _source_attempts_used_v395,_drop_source_pending_v402
    from .event_queue_v383 import (_hello_first_v383,_select_routable_slot_v67,
        _v319_dsdv_poll_waiting_list,_v316_start_source_direct_ack,
        _v316_finish_source_direct_ack)
    from .event_finish_v383 import _finish_tx_v67
    from .routing_v312 import (_v315_purge_dsdv,_v312_hello_due,
        _v315_snapshot_hello,_v315_ctrl_pop)
    from .mac_rng_v251 import mac_next_state_v251,mac_draw_v251

    @wp.func(inline=False)
    def _barrier1_finish_tx_v395(s:wp.ref[NetworkBuffersV67],dims:SimDimsV67,e:int,t:int,
                                  noise_w:float,snr_th:float):
        for r in range(dims.n_radio):
            if s.radio_alive[e,r]==wp.uint8(0):continue
            if dims.neighbor82_v377!=0 and s.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                continue  # no completion/delivery of in-flight frames in blackout
            if s.deadline[e,r]==t and (int(s.state[e,r])==ST_TX or int(s.state[e,r])==ST_TX_ACK):
                _finish_tx_v67(s,dims,e,r,noise_w,snr_th)
                if s.overflow[e]!=wp.uint8(0):return
        if dims.route_mode==2:
            for r in range(dims.n_radio):
                if s.radio_alive[e,r]==wp.uint8(0):continue
                if dims.neighbor82_v377!=0 and s.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                    continue  # physical hop ACK sidecars also obey radio blackout
                for ack_k in range(SOURCE_PHY_ACK_CAP):
                    if s.direct_ack_end[e,r+ack_k*dims.n_radio]==t:
                        _v316_finish_source_direct_ack(NV411_v316_finish_source_direct_ack_0(ack_extra_energy_j_v392=s.ack_extra_energy_j_v392,active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_pid=s.direct_ack_pid,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,now=s.now,q_count=s.q_count,q_order=s.q_order),NV411_v316_finish_source_direct_ack_1(q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,rx_corrupt=s.rx_corrupt,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy),NV411_v316_finish_source_direct_ack_2(source_direct_ack_last_sinr_db=s.source_direct_ack_last_sinr_db,source_direct_ack_phy_fail=s.source_direct_ack_phy_fail,source_direct_ack_phy_ok=s.source_direct_ack_phy_ok,state=s.state,stats_mac_ack=s.stats_mac_ack,tx_airtime=s.tx_airtime,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current,wait_ack_deadline=s.wait_ack_deadline,wait_ack_nh=s.wait_ack_nh,wait_ack_pid=s.wait_ack_pid),dims,e,r,ack_k,noise_w,snr_th)
                        if s.overflow[e]!=wp.uint8(0):return

    @wp.func(inline=False)
    def _next_busy_cca_poll_v415(
        alive:wp.array2d(dtype=wp.uint8),state:wp.array2d(dtype=wp.int8),
        deadline:wp.array2d(dtype=wp.int32),ack_end:wp.array2d(dtype=wp.int32),
        dims:SimDimsV67,e:int,t:int)->int:
        """Skip redundant busy CCA polls only until the first possible carrier change.

        The channel geometry is fixed within the mission tick. The active
        transmitter cannot vanish before its scheduled PHY completion. Keep
        the original slot-poll lattice and never cross a possible TX end.
        """
        due=t+dims.slot_us
        earliest_end=NEVER_US
        for tx in range(dims.n_radio):
            if alive[e,tx]==wp.uint8(0):continue
            st=int(state[e,tx])
            if st==ST_TX or st==ST_TX_ACK:
                fin=deadline[e,tx]
                if fin>t and fin<earliest_end:earliest_end=fin
            if dims.route_mode==2:
                for ack_k in range(SOURCE_PHY_ACK_CAP):
                    idx=tx+ack_k*dims.n_radio
                    fin=ack_end[e,idx]
                    if fin>t and fin<earliest_end:earliest_end=fin
        if earliest_end!=NEVER_US:
            delta=earliest_end-t
            slots=(delta+dims.slot_us-1)//dims.slot_us
            if slots>1:due=t+slots*dims.slot_us
        return due

    @wp.func(inline=False)
    def _barrier2_listen_polls_v395(s:wp.ref[NetworkBuffersV67],dims:SimDimsV67,e:int,t_min:int,
                                    tx_p:float,cca_th:float):
        for r in range(dims.n_radio):
            if s.radio_alive[e,r]==wp.uint8(0):continue
            if dims.neighbor82_v377!=0 and s.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                continue
            # Original DSDV purge runs at 0.5s independent from
            # periodic HELLO (0.5s + routing jitter). Do NOT alias them.
            if dims.route_mode == 2 and s.source_listen_poll_due[e,r + dims.n_radio] == t_min:
                if _busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state),dims,e,r,tx_p,cca_th) != 0:
                    s.source_listen_poll_due[e,r + dims.n_radio] = _next_busy_cca_poll_v415(s.radio_alive,s.state,s.deadline,s.direct_ack_end,dims,e,t_min)
                else:
                    s.source_listen_poll_due[e,r + dims.n_radio] = NEVER_US
            if dims.route_mode == 2 and s.source_listen_poll_due[e,r] == t_min:
                s.source_listen_poll_due[e,r] = NEVER_US
                st_poll = int(s.state[e,r])
                if (st_poll == ST_DIFS or st_poll == ST_BACKOFF) and (
                    _busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state),dims,e,r,tx_p,cca_th) != 0
                ):
                    if st_poll == ST_BACKOFF:
                        rem = s.deadline[e,r] - t_min
                        s.backoff_rem[e,r] = rem if rem > 0 else 0
                        s.frozen[e,r] = wp.uint8(1)
                    s.state[e,r] = wp.int8(ST_IDLE)
                    s.deadline[e,r] = NEVER_US
                    if s.source_listen_poll_due[e,r + dims.n_radio] == NEVER_US:
                        s.source_listen_poll_due[e,r + dims.n_radio] = t_min + dims.slot_us

    @wp.func(inline=False)
    def _barrier3_timers_v395(s:wp.ref[NetworkBuffersV67],dims:SimDimsV67,e:int,t_min:int):
        for r in range(dims.n_radio):
            if s.radio_alive[e,r]==wp.uint8(0):continue
            if dims.neighbor82_v377!=0 and s.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                if s.hello_due[e,r]<=t_min:
                    # Keep the same per-node HELLO jitter as the normal
                    # scheduler when the blackout postpones a due frame.
                    if dims.upstream_hello_jitter != 0:
                        next_rng=mac_next_state_v251(s.hello_rng[e,r])
                        s.hello_rng[e,r]=next_rng
                        jitter_us=HELLO_JITTER_MIN_US+int(
                            mac_draw_v251(next_rng) % wp.uint32(HELLO_JITTER_MAX_US-HELLO_JITTER_MIN_US+1))
                        s.hello_due[e,r]=t_min+HELLO_INT_US+jitter_us
                    else:
                        s.hello_due[e,r]=t_min+HELLO_INT_US
                # This worker's source waiting-list poll is part of the event
                # heap even without packets. Advance it, or the loop spins at
                # the same t_min until 4096-event overflow and freezes World.
                if s.dsdv_purge_due[e,r+ dims.n_radio]<=t_min:
                    s.dsdv_purge_due[e,r+dims.n_radio]=t_min+DSDV_WAITING_POLL_US
                if s.dsdv_purge_due[e,r]<=t_min:
                    s.dsdv_purge_due[e,r]=t_min+DSDV_PURGE_US
                # ACK-wait was suspended once at step entry in events_v67.
                for ack_k in range(SOURCE_PHY_ACK_CAP):
                    idx=r+ack_k*dims.n_radio
                    if s.direct_ack_due[e,idx]<=t_min:
                        s.direct_ack_due[e,idx]=NEVER_US
                    if s.direct_ack_end[e,idx]<=t_min:
                        s.direct_ack_end[e,idx]=NEVER_US
                continue  # postpone HELLO and MAC work; do not charge TX
            if dims.route_mode == 2 and dims.neighbor82_v377 == 0 and s.dsdv_purge_due[e, r] <= t_min:
                _v315_purge_dsdv(NV411_v315_purge_dsdv_0(dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_last_nh=s.dsdv_last_nh,dsdv_trigger_generated=s.dsdv_trigger_generated,hello_pending=s.hello_pending,hello_rng=s.hello_rng,next_pid=s.next_pid,overflow=s.overflow,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop),NV411_v315_purge_dsdv_1(route_mask=s.route_mask,route_seq=s.route_seq,stats_control_generated_v312=s.stats_control_generated_v312,tx_arrival_next=s.tx_arrival_next), dims, e, r, t_min)
                s.dsdv_purge_due[e, r] = t_min + DSDV_PURGE_US
            if dims.route_mode == 2 and dims.neighbor82_v377 == 0 and s.dsdv_purge_due[e, r + dims.n_radio] <= t_min:
                _v319_dsdv_poll_waiting_list(NV411_v319_dsdv_poll_waiting_list_0(now=s.now,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl),NV411_v319_dsdv_poll_waiting_list_1(q_used=s.q_used,route_expiry=s.route_expiry,route_hop=s.route_hop,stats_ttl=s.stats_ttl,tx_arrival_next=s.tx_arrival_next),dims,e,r,t_min)
                s.dsdv_purge_due[e, r + dims.n_radio] = t_min + DSDV_WAITING_POLL_US
            if s.hello_due[e, r] <= t_min:
                if dims.route_mode == 2:
                    # For V377 the same FIFO emits 82B HELLO but NO DV
                    # advertisement, trigger flood, or multihop routes.
                    # _v312_hello_due creates a real pending FIFO entry
                    # and accounts one generated source HELLO packet.
                    _v312_hello_due(NV411_v312_hello_due_0(dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,hello_pending=s.hello_pending,hello_rng=s.hello_rng,next_pid=s.next_pid,overflow=s.overflow,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_seq=s.route_seq,stats_control_generated_v312=s.stats_control_generated_v312),NV411_v312_hello_due_1(tx_arrival_next=s.tx_arrival_next), dims, e, r, t_min)
                else:
                    if dims.route_mode != 0:
                        wp.atomic_add(s.stats_control_generated_v312, e, 1)
                        _v312_hello_due(NV411_v312_hello_due_0(dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,hello_pending=s.hello_pending,hello_rng=s.hello_rng,next_pid=s.next_pid,overflow=s.overflow,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_seq=s.route_seq,stats_control_generated_v312=s.stats_control_generated_v312),NV411_v312_hello_due_1(tx_arrival_next=s.tx_arrival_next), dims, e, r, t_min)
                    s.hello_pending[e, r] = wp.uint8(1)
                if dims.route_mode == 0 and dims.neighbor82_v377 == 0:
                    for d in range(dims.n_radio):
                        if s.route_expiry[e, r, d] <= t_min:
                            s.route_hop[e, r, d] = wp.int8(-1)
                            s.route_dist[e, r, d] = wp.int8(127)
                            s.route_mask[e, r, d] = wp.uint32(0)
                            s.route_expiry[e, r, d] = 0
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

    @wp.func(inline=False)
    def _handle_ack_timeout_v395(nv_0: NV411_handle_ack_timeout_v395_0,nv_1: NV411_handle_ack_timeout_v395_1,nv_2: NV411_handle_ack_timeout_v395_2,dims:SimDimsV67,e:int,r:int,
                                  t:int,decoupled:int):
        ret=int(nv_1.retries[e,r])+1
        slot=int(nv_0.active_slot[e,r])
        if dims.route_mode==2 and slot>=0:
            ret=wp.max(ret,_source_attempts_used_v395(nv_0.overflow,nv_1.q_seq,nv_1.q_src,nv_1.q_type,nv_1.q_upstream_ttl,nv_1.source_attempt_count,nv_1.source_attempt_expiry,nv_1.source_attempt_key,dims,e,r,slot,t))
            if nv_0.overflow[e]!=wp.uint8(0):return
        nv_1.retries[e,r]=wp.uint8(ret)
        wp.atomic_add(nv_2.stats_retry,e,1)
        if ret>=dims.max_retx:
            wp.atomic_add(nv_1.stats_drop,e,1)
            bad_nh=int(-1)
            if dims.route_mode==0:
                bad_nh=int(nv_2.wait_ack_nh[e,r]) if decoupled!=0 else int(nv_0.next_hop[e,r])
            if bad_nh>=0:
                for dst in range(dims.n_radio):
                    if int(nv_1.route_hop[e,r,dst])==bad_nh:
                        nv_1.route_hop[e,r,dst]=wp.int8(-1)
                        nv_1.route_dist[e,r,dst]=wp.int8(127)
                        nv_1.route_mask[e,r,dst]=wp.uint32(0)
                        nv_1.route_expiry[e,r,dst]=0
            for p in range(int(nv_0.q_count[e,r])):
                if int(nv_0.q_order[e,r,p])==slot:
                    _drop_source_pending_v402(nv_0.now,nv_0.pending_dst,nv_0.pending_entries,nv_0.pending_expiry,nv_0.pending_seq,nv_0.pending_valid,nv_0.q_dst,nv_1.q_seq,nv_1.q_src,nv_1.q_type,nv_1.q_upstream_ttl,dims,e,r,slot)
                    _qpop_pos_v67(nv_0.q_count,nv_0.q_order,nv_1.q_used,e,r,p)
                    break
            nv_0.active_slot[e,r]=wp.int16(-1)
            nv_1.retries[e,r]=wp.uint8(0)
            nv_0.frozen[e,r]=wp.uint8(0)
            nv_0.backoff_rem[e,r]=0
            nv_0.backoff_rem[e,r+dims.n_radio]=0
        if decoupled!=0:
            nv_2.wait_ack_deadline[e,r]=NEVER_US
            nv_2.wait_ack_pid[e,r]=-1
            nv_2.wait_ack_nh[e,r]=wp.int8(-1)
        else:
            nv_1.state[e,r]=wp.int8(ST_IDLE)
            nv_0.deadline[e,r]=NEVER_US

    @wp.func(inline=False)
    def _barrier3_ack_timeouts_v395(s:wp.ref[NetworkBuffersV67],dims:SimDimsV67,e:int,t:int):
        for r in range(dims.n_radio):
            if s.radio_alive[e,r]==wp.uint8(0):continue
            if int(s.state[e,r])==ST_WAIT_ACK and s.deadline[e,r]==t:
                _handle_ack_timeout_v395(NV411_handle_ack_timeout_v395_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,frozen=s.frozen,next_hop=s.next_hop,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_order=s.q_order),NV411_handle_ack_timeout_v395_1(q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,state=s.state,stats_drop=s.stats_drop),NV411_handle_ack_timeout_v395_2(stats_retry=s.stats_retry,wait_ack_deadline=s.wait_ack_deadline,wait_ack_nh=s.wait_ack_nh,wait_ack_pid=s.wait_ack_pid),dims,e,r,t,0)
            if dims.decouple_wait_ack!=0 and s.wait_ack_deadline[e,r]==t:
                _handle_ack_timeout_v395(NV411_handle_ack_timeout_v395_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,frozen=s.frozen,next_hop=s.next_hop,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_order=s.q_order),NV411_handle_ack_timeout_v395_1(q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,state=s.state,stats_drop=s.stats_drop),NV411_handle_ack_timeout_v395_2(stats_retry=s.stats_retry,wait_ack_deadline=s.wait_ack_deadline,wait_ack_nh=s.wait_ack_nh,wait_ack_pid=s.wait_ack_pid),dims,e,r,t,1)

    @wp.func(inline=False)
    def _barrier5_start_tx_v395(s:wp.ref[NetworkBuffersV67],dims:SimDimsV67,e:int,t_min:int,
                                 tx_p:float,cca_th:float,noise_w:float,snr_th:float,
                                 ready_mask:wp.uint32):
        for r in range(dims.n_radio):
            if s.radio_alive[e,r]==wp.uint8(0):continue
            if dims.neighbor82_v377!=0 and s.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                if (int(s.state[e,r])==ST_DIFS or int(s.state[e,r])==ST_BACKOFF
                        or int(s.state[e,r])==ST_SIFS):
                    s.state[e,r]=wp.int8(ST_IDLE)
                    s.deadline[e,r]=NEVER_US
                continue  # no TX, no dequeue, no retry, no RF energy
            st=int(s.state[e,r])
            if st == ST_BACKOFF and s.deadline[e, r] == t_min:
                if (ready_mask & (wp.uint32(1) << wp.uint32(r))) == wp.uint32(0):
                    if dims.route_mode==2 and s.backoff_rem[e,r+dims.n_radio]!=0:
                        s.frozen[e,r]=wp.uint8(1)
                        s.backoff_rem[e,r]=0
                        if s.source_listen_poll_due[e,r+dims.n_radio]==NEVER_US:
                            s.source_listen_poll_due[e,r+dims.n_radio]=t_min+dims.slot_us
                    s.state[e, r] = wp.int8(ST_IDLE)
                    s.deadline[e, r] = NEVER_US
                else:
                    # Source Drone.feed_packet() consumes one mixed FIFO.
                    # Preserve enqueue order across DATA and DSDV HELLO;
                    # a MAC retransmit remains attached to its active frame.
                    phys0 = _select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,dsdv_purge_due=s.dsdv_purge_due,frozen=s.frozen,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order),NV411_select_routable_slot_v67_1(q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl), dims, e, r, t_min) if int(s.q_count[e, r]) > 0 else -1
                    hello_first = _hello_first_v383(s.active_slot,s.dsdv_ctrl_arrival,s.dsdv_ctrl_head,s.hello_pending,s.q_arrival,s.retries,dims,e,r,phys0) != 0
                    if hello_first:
                        s.active_slot[e, r] = wp.int16(-1)
                        pid = int(0)
                        if dims.route_mode == 2:
                            head = int(s.dsdv_ctrl_head[e,r])
                            s.dsdv_purge_due[e,r + 2*dims.n_radio] = s.dsdv_ctrl_ids[e,r,head + DSDV_CTRL_CAP]
                            if dims.neighbor82_v377 != 0:
                                s.hello_dv_seq[e,r,r]=s.dsdv_ctrl_ids[e,r,head+2*DSDV_CTRL_CAP]
                            token = _v315_ctrl_pop(s.dsdv_ctrl_count,s.dsdv_ctrl_head,s.dsdv_ctrl_ids,s.hello_pending,s.overflow, e, r)
                            pid = wp.abs(token)
                            s.dsdv_active_trigger_id[e, r] = token if token > 0 else 0
                            # Source HelloPacket references the sender's route
                            # table; snapshot at TX rather than packet generation.
                            _v315_snapshot_hello(s.active_slot,s.hello_dv_dist,s.hello_dv_hop,s.hello_dv_mask,s.hello_dv_seq,s.route_dist,s.route_hop,s.route_mask,s.route_seq,s.state, dims, e, r)
                        else:
                            s.hello_pending[e, r] = wp.uint8(0)
                            _v315_snapshot_hello(s.active_slot,s.hello_dv_dist,s.hello_dv_hop,s.hello_dv_mask,s.hello_dv_seq,s.route_dist,s.route_hop,s.route_mask,s.route_seq,s.state,dims,e,r)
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
            if s.overflow[e]!=wp.uint8(0):return
            if int(s.state[e,r])==ST_TX or int(s.state[e,r])==ST_TX_ACK:
                s.frozen[e,r]=wp.uint8(0)
                s.backoff_rem[e,r]=0
                s.backoff_rem[e,r+dims.n_radio]=0
        # Direct hop-ACK sidecars start only AFTER main TX contenders share one ready_mask.
        if dims.route_mode==2:
            for r in range(dims.n_radio):
                if s.radio_alive[e,r]==wp.uint8(0):continue
                if dims.neighbor82_v377!=0 and s.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                    continue
                for ack_k in range(SOURCE_PHY_ACK_CAP):
                    if s.direct_ack_due[e,r+ack_k*dims.n_radio]==t_min:
                        _v316_start_source_direct_ack(s,dims,e,r,ack_k,tx_p,cca_th,noise_w,snr_th,ready_mask)
                        if s.overflow[e]!=wp.uint8(0):return

if HAS_WARP:
    @wp.func(inline=False)
    def _clear_step_accumulators_v395(nb_ack_extra_energy_j_v392: wp.array2d(dtype=wp.float32),nb_data_extra_energy_j: wp.array2d(dtype=wp.float32),nb_data_tx_airtime_us: wp.array2d(dtype=wp.int32),nb_hello_extra_energy_j: wp.array2d(dtype=wp.float32),nb_hello_tx_airtime_us: wp.array2d(dtype=wp.int32),nb_radio_listen_energy_j: wp.array2d(dtype=wp.float32),nb_rx_decoded_airtime_us: wp.array2d(dtype=wp.int32),nb_tx_airtime: wp.array2d(dtype=wp.int32),nb_tx_union_airtime_us_v388: wp.array2d(dtype=wp.int32),dims:SimDimsV67,e:int):
        for r in range(dims.n_radio):
            nb_tx_airtime[e,r]=0
            nb_hello_extra_energy_j[e,r]=0.0
            nb_hello_tx_airtime_us[e,r]=0
            nb_data_extra_energy_j[e,r]=0.0
            nb_ack_extra_energy_j_v392[e,r]=0.0
            nb_data_tx_airtime_us[e,r]=0
            nb_rx_decoded_airtime_us[e,r]=0
            nb_tx_union_airtime_us_v388[e,r]=0
            nb_radio_listen_energy_j[e,r]=0.0
