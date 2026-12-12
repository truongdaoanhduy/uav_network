"""D4-02: event-phase barriers for same-timestamp PHY/ACK/MAC ordering.

No host readback; deterministic per-world Warp kernel, with caller-controlled
radio mask and shared event budget. Production still uses Neighbor82 route mode.
"""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.state_v67 import (
        wp, NetworkBuffersV67,SimDimsV67, ST_TX,ST_TX_ACK,ST_DIFS,ST_BACKOFF,
        ST_IDLE,ST_WAIT_ACK,ST_SIFS,NEVER_US,PKT_DATA,PKT_E2E_ACK,
        UPSTREAM_HELLO_US,HELLO_V89_TX_US,NEIGHBOR82_TX_US,
        E2E_ACK_FRAME_US,TX_MAC_ACK_US,HELLO_INT_US,
        HELLO_JITTER_MIN_US,HELLO_JITTER_MAX_US,DSDV_PURGE_US,
        DSDV_WAITING_POLL_US,DSDV_CTRL_CAP,SOURCE_PHY_ACK_CAP,
    )
    from .mac_v67 import (_busy_v67,_start_v67,_qpop_pos_v67)
    from .mac_storage_v383 import _source_attempts_used_v395
    from .event_queue_v383 import (_hello_first_v383,_select_routable_slot_v67,
        _v319_dsdv_poll_waiting_list,_v316_start_source_direct_ack,
        _v316_finish_source_direct_ack)
    from .event_finish_v383 import _finish_tx_v67
    from .routing_v312 import (_v315_purge_dsdv,_v312_hello_due,
        _v315_snapshot_hello,_v315_ctrl_pop)
    from .mac_rng_v251 import mac_next_state_v251,mac_draw_v251

    @wp.func
    def _barrier1_finish_tx_v395(s:NetworkBuffersV67,dims:SimDimsV67,e:int,t:int,
                                  noise_w:float,snr_th:float):
        for r in range(dims.n_radio):
            if s.radio_alive[e,r]==wp.uint8(0):continue
            if s.deadline[e,r]==t and (int(s.state[e,r])==ST_TX or int(s.state[e,r])==ST_TX_ACK):
                _finish_tx_v67(s,dims,e,r,noise_w,snr_th)
                if s.overflow[e]!=wp.uint8(0):return
        if dims.route_mode==2:
            for r in range(dims.n_radio):
                if s.radio_alive[e,r]==wp.uint8(0):continue
                for ack_k in range(SOURCE_PHY_ACK_CAP):
                    if s.direct_ack_end[e,r+ack_k*dims.n_radio]==t:
                        _v316_finish_source_direct_ack(s,dims,e,r,ack_k,noise_w,snr_th)
                        if s.overflow[e]!=wp.uint8(0):return

    @wp.func
    def _barrier2_listen_polls_v395(s:NetworkBuffersV67,dims:SimDimsV67,e:int,t_min:int,
                                    tx_p:float,cca_th:float):
        for r in range(dims.n_radio):
            if s.radio_alive[e,r]==wp.uint8(0):continue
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

    @wp.func
    def _barrier3_timers_v395(s:NetworkBuffersV67,dims:SimDimsV67,e:int,t_min:int):
        for r in range(dims.n_radio):
            if s.radio_alive[e,r]==wp.uint8(0):continue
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

    @wp.func
    def _handle_ack_timeout_v395(s:NetworkBuffersV67,dims:SimDimsV67,e:int,r:int,
                                  t:int,decoupled:int):
        ret=int(s.retries[e,r])+1
        slot=int(s.active_slot[e,r])
        if dims.route_mode==2 and slot>=0:
            ret=wp.max(ret,_source_attempts_used_v395(s,dims,e,r,slot,t))
            if s.overflow[e]!=wp.uint8(0):return
        s.retries[e,r]=wp.uint8(ret)
        wp.atomic_add(s.stats_retry,e,1)
        if ret>=dims.max_retx:
            wp.atomic_add(s.stats_drop,e,1)
            bad_nh=int(-1)
            if dims.route_mode==0:
                bad_nh=int(s.wait_ack_nh[e,r]) if decoupled!=0 else int(s.next_hop[e,r])
            if bad_nh>=0:
                for dst in range(dims.n_radio):
                    if int(s.route_hop[e,r,dst])==bad_nh:
                        s.route_hop[e,r,dst]=wp.int8(-1)
                        s.route_dist[e,r,dst]=wp.int8(127)
                        s.route_mask[e,r,dst]=wp.uint32(0)
                        s.route_expiry[e,r,dst]=0
            for p in range(int(s.q_count[e,r])):
                if int(s.q_order[e,r,p])==slot:
                    _qpop_pos_v67(s,e,r,p)
                    break
            s.active_slot[e,r]=wp.int16(-1)
            s.retries[e,r]=wp.uint8(0)
            s.frozen[e,r]=wp.uint8(0)
            s.backoff_rem[e,r]=0
        if decoupled!=0:
            s.wait_ack_deadline[e,r]=NEVER_US
            s.wait_ack_pid[e,r]=-1
            s.wait_ack_nh[e,r]=wp.int8(-1)
        else:
            s.state[e,r]=wp.int8(ST_IDLE)
            s.deadline[e,r]=NEVER_US

    @wp.func
    def _barrier3_ack_timeouts_v395(s:NetworkBuffersV67,dims:SimDimsV67,e:int,t:int):
        for r in range(dims.n_radio):
            if s.radio_alive[e,r]==wp.uint8(0):continue
            if int(s.state[e,r])==ST_WAIT_ACK and s.deadline[e,r]==t:
                _handle_ack_timeout_v395(s,dims,e,r,t,0)
            if dims.decouple_wait_ack!=0 and s.wait_ack_deadline[e,r]==t:
                _handle_ack_timeout_v395(s,dims,e,r,t,1)

    @wp.func
    def _barrier5_start_tx_v395(s:NetworkBuffersV67,dims:SimDimsV67,e:int,t_min:int,
                                 tx_p:float,cca_th:float,noise_w:float,snr_th:float,
                                 ready_mask:wp.uint32):
        for r in range(dims.n_radio):
            if s.radio_alive[e,r]==wp.uint8(0):continue
            st=int(s.state[e,r])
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
                            _v315_snapshot_hello(s,dims,e,r)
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
                for ack_k in range(SOURCE_PHY_ACK_CAP):
                    if s.direct_ack_due[e,r+ack_k*dims.n_radio]==t_min:
                        _v316_start_source_direct_ack(s,dims,e,r,ack_k,tx_p,cca_th,noise_w,snr_th,ready_mask)
                        if s.overflow[e]!=wp.uint8(0):return

if HAS_WARP:
    @wp.func
    def _clear_step_accumulators_v395(s:NetworkBuffersV67,dims:SimDimsV67,e:int):
        for r in range(dims.n_radio):
            s.tx_airtime[e,r]=0
            s.hello_extra_energy_j[e,r]=0.0
            s.hello_tx_airtime_us[e,r]=0
            s.data_extra_energy_j[e,r]=0.0
            s.ack_extra_energy_j_v392[e,r]=0.0
            s.data_tx_airtime_us[e,r]=0
            s.rx_decoded_airtime_us[e,r]=0
            s.tx_union_airtime_us_v388[e,r]=0
            s.radio_listen_energy_j[e,r]=0.0
