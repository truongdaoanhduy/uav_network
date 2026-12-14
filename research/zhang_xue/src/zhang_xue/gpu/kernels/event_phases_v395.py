"""D4-02: event-phase barriers for same-timestamp PHY/ACK/MAC ordering.

No host readback; deterministic per-world Warp kernel, with caller-controlled
radio mask and shared event budget. Production still uses Neighbor82 route mode.
"""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.network_view_v418_barrier1_finish_tx_v395 import NV418_barrier1_finish_tx_v395_0,NV418_barrier1_finish_tx_v395_1,NV418_barrier1_finish_tx_v395_2,NV418_barrier1_finish_tx_v395_3,NV418_barrier1_finish_tx_v395_4,NV418_barrier1_finish_tx_v395_5,NV418_barrier1_finish_tx_v395_6,NV418_barrier1_finish_tx_v395_7,NV418_barrier1_finish_tx_v395_8
    from zhang_xue.gpu.network_view_v418_finish_tx_v67 import NV418_finish_tx_v67_0,NV418_finish_tx_v67_1,NV418_finish_tx_v67_2,NV418_finish_tx_v67_3,NV418_finish_tx_v67_4,NV418_finish_tx_v67_5,NV418_finish_tx_v67_6,NV418_finish_tx_v67_7
    from zhang_xue.gpu.network_view_v418_barrier5_start_tx_v395 import NV418_barrier5_start_tx_v395_0,NV418_barrier5_start_tx_v395_1,NV418_barrier5_start_tx_v395_2,NV418_barrier5_start_tx_v395_3,NV418_barrier5_start_tx_v395_4
    from zhang_xue.gpu.network_view_v418_start_v67 import NV418_start_v67_0,NV418_start_v67_1,NV418_start_v67_2,NV418_start_v67_3
    from zhang_xue.gpu.network_view_v418_v316_start_source_direct_ack import NV418_v316_start_source_direct_ack_0,NV418_v316_start_source_direct_ack_1,NV418_v316_start_source_direct_ack_2
    from zhang_xue.gpu.network_view_v418_barrier3_ack_timeouts_v395 import NV418_barrier3_ack_timeouts_v395_0,NV418_barrier3_ack_timeouts_v395_1
    from zhang_xue.gpu.network_view_v418_barrier3_timers_v395 import NV418_barrier3_timers_v395_0,NV418_barrier3_timers_v395_1,NV418_barrier3_timers_v395_2
    from zhang_xue.gpu.network_view_v418_barrier2_listen_polls_v395 import NV418_barrier2_listen_polls_v395_0,NV418_barrier2_listen_polls_v395_1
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
    def _barrier1_finish_tx_v395(nv_0: NV418_barrier1_finish_tx_v395_0,nv_1: NV418_barrier1_finish_tx_v395_1,nv_2: NV418_barrier1_finish_tx_v395_2,nv_3: NV418_barrier1_finish_tx_v395_3,nv_4: NV418_barrier1_finish_tx_v395_4,nv_5: NV418_barrier1_finish_tx_v395_5,nv_6: NV418_barrier1_finish_tx_v395_6,nv_7: NV418_barrier1_finish_tx_v395_7,nv_8: NV418_barrier1_finish_tx_v395_8,dims:SimDimsV67,e:int,t:int,
                                  noise_w:float,snr_th:float):
        for r in range(dims.n_radio):
            if nv_5.radio_alive[e,r]==wp.uint8(0):continue
            if dims.neighbor82_v377!=0 and nv_5.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                continue  # no completion/delivery of in-flight frames in blackout
            if nv_0.deadline[e,r]==t and (int(nv_7.state[e,r])==ST_TX or int(nv_7.state[e,r])==ST_TX_ACK):
                _finish_tx_v67(NV418_finish_tx_v67_0(ack_dst=nv_0.ack_dst,ack_extra_energy_j_v392=nv_0.ack_extra_energy_j_v392,ack_origin_gen=nv_0.ack_origin_gen,ack_pid=nv_0.ack_pid,active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,data_extra_energy_j=nv_0.data_extra_energy_j,data_tx_airtime_us=nv_0.data_tx_airtime_us,deadline=nv_0.deadline,delivered_ack_ptr=nv_0.delivered_ack_ptr,delivered_ack_seq=nv_0.delivered_ack_seq,delivered_ptr=nv_0.delivered_ptr,delivered_seq=nv_0.delivered_seq,direct_ack_dst=nv_0.direct_ack_dst,direct_ack_due=nv_0.direct_ack_due,direct_ack_end=nv_0.direct_ack_end,direct_ack_pid=nv_0.direct_ack_pid,direct_ack_power_v392=nv_0.direct_ack_power_v392),NV418_finish_tx_v67_1(dsdv_active_trigger_id=nv_1.dsdv_active_trigger_id,dsdv_control_enqueued=nv_1.dsdv_control_enqueued,dsdv_control_lost=nv_1.dsdv_control_lost,dsdv_ctrl_arrival=nv_1.dsdv_ctrl_arrival,dsdv_ctrl_count=nv_1.dsdv_ctrl_count,dsdv_ctrl_head=nv_1.dsdv_ctrl_head,dsdv_ctrl_ids=nv_1.dsdv_ctrl_ids,dsdv_delivered_bitmap=nv_1.dsdv_delivered_bitmap,dsdv_feed_poll_phase=nv_1.dsdv_feed_poll_phase,dsdv_last_nh=nv_1.dsdv_last_nh,dsdv_purge_due=nv_1.dsdv_purge_due,dsdv_seen_ids=nv_1.dsdv_seen_ids,dsdv_trigger_rebroadcast=nv_1.dsdv_trigger_rebroadcast,dsdv_trigger_rx=nv_1.dsdv_trigger_rx,frame_tx_power=nv_1.frame_tx_power,frozen=nv_1.frozen,gain=nv_1.gain,gcs_last_rx_us=nv_1.gcs_last_rx_us),NV418_finish_tx_v67_2(gcs_latest=nv_2.gcs_latest,gcs_max_gain_v364=nv_2.gcs_max_gain_v364,gcs_max_neg_hwm=nv_2.gcs_max_neg_hwm,gcs_max_pos_hwm=nv_2.gcs_max_pos_hwm,gcs_novel_evidence_v362=nv_2.gcs_novel_evidence_v362,gcs_trigger_gen=nv_2.gcs_trigger_gen,gcs_trigger_rx_us=nv_2.gcs_trigger_rx_us,hello_active_at_us=nv_2.hello_active_at_us,hello_active_pose=nv_2.hello_active_pose,hello_active_xyz=nv_2.hello_active_xyz,hello_dv_dist=nv_2.hello_dv_dist,hello_dv_hop=nv_2.hello_dv_hop,hello_dv_mask=nv_2.hello_dv_mask,hello_dv_seq=nv_2.hello_dv_seq,hello_extra_energy_j=nv_2.hello_extra_energy_j,hello_pending=nv_2.hello_pending,hello_rng=nv_2.hello_rng,hello_rx_at_us=nv_2.hello_rx_at_us),NV418_finish_tx_v67_3(hello_rx_pose=nv_3.hello_rx_pose,hello_rx_xyz=nv_3.hello_rx_xyz,hello_tx_airtime_us=nv_3.hello_tx_airtime_us,ledger_gen=nv_3.ledger_gen,ledger_neg=nv_3.ledger_neg,ledger_pos=nv_3.ledger_pos,ledger_rx_age_s=nv_3.ledger_rx_age_s,mission_epoch_us=nv_3.mission_epoch_us,next_hop=nv_3.next_hop,next_pid=nv_3.next_pid,now=nv_3.now,overflow=nv_3.overflow,pdr_cohort_v308_enabled=nv_3.pdr_cohort_v308_enabled,pdr_expiry=nv_3.pdr_expiry,pdr_expiry_v308=nv_3.pdr_expiry_v308,pdr_gcs_received=nv_3.pdr_gcs_received,pdr_invalid=nv_3.pdr_invalid,pdr_offer_idx=nv_3.pdr_offer_idx),NV418_finish_tx_v67_4(pdr_seq=nv_4.pdr_seq,pdr_seq_v308=nv_4.pdr_seq_v308,peer_max_gain_v364=nv_4.peer_max_gain_v364,peer_novel_evidence_v364=nv_4.peer_novel_evidence_v364,pending_dst=nv_4.pending_dst,pending_entries=nv_4.pending_entries,pending_expiry=nv_4.pending_expiry,pending_seq=nv_4.pending_seq,pending_valid=nv_4.pending_valid,pending_word0=nv_4.pending_word0,q_arrival=nv_4.q_arrival,q_count=nv_4.q_count,q_dst=nv_4.q_dst,q_entries=nv_4.q_entries,q_expiry=nv_4.q_expiry,q_hops=nv_4.q_hops,q_order=nv_4.q_order,q_pid=nv_4.q_pid),NV418_finish_tx_v67_5(q_seq=nv_5.q_seq,q_src=nv_5.q_src,q_type=nv_5.q_type,q_upstream_ttl=nv_5.q_upstream_ttl,q_used=nv_5.q_used,q_visited=nv_5.q_visited,q_word0=nv_5.q_word0,q_word1=nv_5.q_word1,radio_alive=nv_5.radio_alive,received_pid=nv_5.received_pid,received_ptr=nv_5.received_ptr,retries=nv_5.retries,route_dist=nv_5.route_dist,route_expiry=nv_5.route_expiry,route_hop=nv_5.route_hop,route_mask=nv_5.route_mask,route_seq=nv_5.route_seq,route_xyz=nv_6.route_xyz),NV418_finish_tx_v67_6(rx_corrupt=nv_6.rx_corrupt,rx_decoded_airtime_us=nv_6.rx_decoded_airtime_us,rx_interf=nv_6.rx_interf,rx_interf_energy=nv_6.rx_interf_energy,rx_interf_inst=nv_6.rx_interf_inst,rx_interf_last_us=nv_6.rx_interf_last_us,rx_lock=nv_6.rx_lock,rx_lock_direct_ack=nv_6.rx_lock_direct_ack,rx_lock_dur_us=nv_6.rx_lock_dur_us,rx_rf_exposure_v383=nv_6.rx_rf_exposure_v383,rx_sig=nv_6.rx_sig,rx_sig_energy=nv_6.rx_sig_energy,source_bench_delivered=nv_6.source_bench_delivered,source_bench_enabled=nv_6.source_bench_enabled,state=nv_7.state,stats_control_generated_v312=nv_7.stats_control_generated_v312,stats_drop=nv_7.stats_drop,stats_e2e=nv_7.stats_e2e),NV418_finish_tx_v67_7(stats_gcs=nv_7.stats_gcs,stats_gcs_delivery_bits_v312=nv_7.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=nv_7.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=nv_7.stats_gcs_hops_v312,stats_loop=nv_7.stats_loop,stats_mac_ack=nv_7.stats_mac_ack,stats_peer=nv_7.stats_peer,stats_ttl=nv_7.stats_ttl,tx_airtime=nv_7.tx_airtime,tx_arrival_next=nv_7.tx_arrival_next,tx_pkt_id=nv_7.tx_pkt_id,tx_power_current=nv_7.tx_power_current,wait_ack_deadline=nv_7.wait_ack_deadline,wait_ack_nh=nv_7.wait_ack_nh,wait_ack_pid=nv_8.wait_ack_pid),dims,e,r,noise_w,snr_th)
                if nv_3.overflow[e]!=wp.uint8(0):return
        if dims.route_mode==2:
            for r in range(dims.n_radio):
                if nv_5.radio_alive[e,r]==wp.uint8(0):continue
                if dims.neighbor82_v377!=0 and nv_5.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                    continue  # physical hop ACK sidecars also obey radio blackout
                for ack_k in range(SOURCE_PHY_ACK_CAP):
                    if nv_0.direct_ack_end[e,r+ack_k*dims.n_radio]==t:
                        _v316_finish_source_direct_ack(NV411_v316_finish_source_direct_ack_0(ack_extra_energy_j_v392=nv_0.ack_extra_energy_j_v392,active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,deadline=nv_0.deadline,direct_ack_dst=nv_0.direct_ack_dst,direct_ack_end=nv_0.direct_ack_end,direct_ack_pid=nv_0.direct_ack_pid,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_purge_due=nv_1.dsdv_purge_due,frame_tx_power=nv_1.frame_tx_power,frozen=nv_1.frozen,gain=nv_1.gain,now=nv_3.now,q_count=nv_4.q_count,q_order=nv_4.q_order),NV411_v316_finish_source_direct_ack_1(q_used=nv_5.q_used,radio_alive=nv_5.radio_alive,retries=nv_5.retries,rx_corrupt=nv_6.rx_corrupt,rx_decoded_airtime_us=nv_6.rx_decoded_airtime_us,rx_interf=nv_6.rx_interf,rx_interf_energy=nv_6.rx_interf_energy,rx_interf_inst=nv_6.rx_interf_inst,rx_interf_last_us=nv_6.rx_interf_last_us,rx_lock=nv_6.rx_lock,rx_lock_direct_ack=nv_6.rx_lock_direct_ack,rx_lock_dur_us=nv_6.rx_lock_dur_us,rx_rf_exposure_v383=nv_6.rx_rf_exposure_v383,rx_sig=nv_6.rx_sig,rx_sig_energy=nv_6.rx_sig_energy),NV411_v316_finish_source_direct_ack_2(source_direct_ack_last_sinr_db=nv_6.source_direct_ack_last_sinr_db,source_direct_ack_phy_fail=nv_6.source_direct_ack_phy_fail,source_direct_ack_phy_ok=nv_6.source_direct_ack_phy_ok,state=nv_7.state,stats_mac_ack=nv_7.stats_mac_ack,tx_airtime=nv_7.tx_airtime,tx_pkt_id=nv_7.tx_pkt_id,tx_power_current=nv_7.tx_power_current,wait_ack_deadline=nv_7.wait_ack_deadline,wait_ack_nh=nv_7.wait_ack_nh,wait_ack_pid=nv_8.wait_ack_pid),dims,e,r,ack_k,noise_w,snr_th)
                        if nv_3.overflow[e]!=wp.uint8(0):return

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
    def _barrier2_listen_polls_v395(nv_0: NV418_barrier2_listen_polls_v395_0,nv_1: NV418_barrier2_listen_polls_v395_1,dims:SimDimsV67,e:int,t_min:int,
                                    tx_p:float,cca_th:float):
        for r in range(dims.n_radio):
            if nv_1.radio_alive[e,r]==wp.uint8(0):continue
            if dims.neighbor82_v377!=0 and nv_1.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                continue
            # Original DSDV purge runs at 0.5s independent from
            # periodic HELLO (0.5s + routing jitter). Do NOT alias them.
            if dims.route_mode == 2 and nv_1.source_listen_poll_due[e,r + dims.n_radio] == t_min:
                if _busy_v67(NV411_busy_v67_0(active_slot=nv_0.active_slot,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,gain=nv_0.gain,hello_pending=nv_0.hello_pending,now=nv_0.now,q_arrival=nv_0.q_arrival,q_count=nv_0.q_count,q_dst=nv_0.q_dst,q_expiry=nv_0.q_expiry),NV411_busy_v67_1(q_order=nv_1.q_order,q_type=nv_1.q_type,q_used=nv_1.q_used,radio_alive=nv_1.radio_alive,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_1.route_hop,state=nv_1.state),dims,e,r,tx_p,cca_th) != 0:
                    nv_1.source_listen_poll_due[e,r + dims.n_radio] = _next_busy_cca_poll_v415(nv_1.radio_alive,nv_1.state,nv_0.deadline,nv_0.direct_ack_end,dims,e,t_min)
                else:
                    nv_1.source_listen_poll_due[e,r + dims.n_radio] = NEVER_US
            if dims.route_mode == 2 and nv_1.source_listen_poll_due[e,r] == t_min:
                nv_1.source_listen_poll_due[e,r] = NEVER_US
                st_poll = int(nv_1.state[e,r])
                if (st_poll == ST_DIFS or st_poll == ST_BACKOFF) and (
                    _busy_v67(NV411_busy_v67_0(active_slot=nv_0.active_slot,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,gain=nv_0.gain,hello_pending=nv_0.hello_pending,now=nv_0.now,q_arrival=nv_0.q_arrival,q_count=nv_0.q_count,q_dst=nv_0.q_dst,q_expiry=nv_0.q_expiry),NV411_busy_v67_1(q_order=nv_1.q_order,q_type=nv_1.q_type,q_used=nv_1.q_used,radio_alive=nv_1.radio_alive,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_1.route_hop,state=nv_1.state),dims,e,r,tx_p,cca_th) != 0
                ):
                    if st_poll == ST_BACKOFF:
                        rem = nv_0.deadline[e,r] - t_min
                        nv_0.backoff_rem[e,r] = rem if rem > 0 else 0
                        nv_0.frozen[e,r] = wp.uint8(1)
                    nv_1.state[e,r] = wp.int8(ST_IDLE)
                    nv_0.deadline[e,r] = NEVER_US
                    if nv_1.source_listen_poll_due[e,r + dims.n_radio] == NEVER_US:
                        nv_1.source_listen_poll_due[e,r + dims.n_radio] = t_min + dims.slot_us

    @wp.func(inline=False)
    def _barrier3_timers_v395(nv_0: NV418_barrier3_timers_v395_0,nv_1: NV418_barrier3_timers_v395_1,nv_2: NV418_barrier3_timers_v395_2,dims:SimDimsV67,e:int,t_min:int):
        for r in range(dims.n_radio):
            if nv_1.radio_alive[e,r]==wp.uint8(0):continue
            if dims.neighbor82_v377!=0 and nv_1.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                if nv_0.hello_due[e,r]<=t_min:
                    # Keep the same per-node HELLO jitter as the normal
                    # scheduler when the blackout postpones a due frame.
                    if dims.upstream_hello_jitter != 0:
                        next_rng=mac_next_state_v251(nv_0.hello_rng[e,r])
                        nv_0.hello_rng[e,r]=next_rng
                        jitter_us=HELLO_JITTER_MIN_US+int(
                            mac_draw_v251(next_rng) % wp.uint32(HELLO_JITTER_MAX_US-HELLO_JITTER_MIN_US+1))
                        nv_0.hello_due[e,r]=t_min+HELLO_INT_US+jitter_us
                    else:
                        nv_0.hello_due[e,r]=t_min+HELLO_INT_US
                # This worker's source waiting-list poll is part of the event
                # heap even without packets. Advance it, or the loop spins at
                # the same t_min until 4096-event overflow and freezes World.
                if nv_0.dsdv_purge_due[e,r+ dims.n_radio]<=t_min:
                    nv_0.dsdv_purge_due[e,r+dims.n_radio]=t_min+DSDV_WAITING_POLL_US
                if nv_0.dsdv_purge_due[e,r]<=t_min:
                    nv_0.dsdv_purge_due[e,r]=t_min+DSDV_PURGE_US
                # ACK-wait was suspended once at step entry in events_v67.
                for ack_k in range(SOURCE_PHY_ACK_CAP):
                    idx=r+ack_k*dims.n_radio
                    if nv_0.direct_ack_due[e,idx]<=t_min:
                        nv_0.direct_ack_due[e,idx]=NEVER_US
                    if nv_0.direct_ack_end[e,idx]<=t_min:
                        nv_0.direct_ack_end[e,idx]=NEVER_US
                continue  # postpone HELLO and MAC work; do not charge TX
            if dims.route_mode == 2 and dims.neighbor82_v377 == 0 and nv_0.dsdv_purge_due[e, r] <= t_min:
                _v315_purge_dsdv(NV411_v315_purge_dsdv_0(dsdv_control_enqueued=nv_0.dsdv_control_enqueued,dsdv_control_lost=nv_0.dsdv_control_lost,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_count=nv_0.dsdv_ctrl_count,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_last_nh=nv_0.dsdv_last_nh,dsdv_trigger_generated=nv_0.dsdv_trigger_generated,hello_pending=nv_0.hello_pending,hello_rng=nv_0.hello_rng,next_pid=nv_0.next_pid,overflow=nv_0.overflow,route_dist=nv_1.route_dist,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop),NV411_v315_purge_dsdv_1(route_mask=nv_2.route_mask,route_seq=nv_2.route_seq,stats_control_generated_v312=nv_2.stats_control_generated_v312,tx_arrival_next=nv_2.tx_arrival_next), dims, e, r, t_min)
                nv_0.dsdv_purge_due[e, r] = t_min + DSDV_PURGE_US
            if dims.route_mode == 2 and dims.neighbor82_v377 == 0 and nv_0.dsdv_purge_due[e, r + dims.n_radio] <= t_min:
                _v319_dsdv_poll_waiting_list(NV411_v319_dsdv_poll_waiting_list_0(now=nv_0.now,pending_dst=nv_0.pending_dst,pending_entries=nv_1.pending_entries,pending_expiry=nv_1.pending_expiry,pending_seq=nv_1.pending_seq,pending_valid=nv_1.pending_valid,q_arrival=nv_1.q_arrival,q_count=nv_1.q_count,q_dst=nv_1.q_dst,q_expiry=nv_1.q_expiry,q_order=nv_1.q_order,q_seq=nv_1.q_seq,q_src=nv_1.q_src,q_type=nv_1.q_type,q_upstream_ttl=nv_1.q_upstream_ttl),NV411_v319_dsdv_poll_waiting_list_1(q_used=nv_1.q_used,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,stats_ttl=nv_2.stats_ttl,tx_arrival_next=nv_2.tx_arrival_next),dims,e,r,t_min)
                nv_0.dsdv_purge_due[e, r + dims.n_radio] = t_min + DSDV_WAITING_POLL_US
            if nv_0.hello_due[e, r] <= t_min:
                if dims.route_mode == 2:
                    # For V377 the same FIFO emits 82B HELLO but NO DV
                    # advertisement, trigger flood, or multihop routes.
                    # _v312_hello_due creates a real pending FIFO entry
                    # and accounts one generated source HELLO packet.
                    _v312_hello_due(NV411_v312_hello_due_0(dsdv_control_enqueued=nv_0.dsdv_control_enqueued,dsdv_control_lost=nv_0.dsdv_control_lost,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_count=nv_0.dsdv_ctrl_count,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,hello_pending=nv_0.hello_pending,hello_rng=nv_0.hello_rng,next_pid=nv_0.next_pid,overflow=nv_0.overflow,route_dist=nv_1.route_dist,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,route_seq=nv_2.route_seq,stats_control_generated_v312=nv_2.stats_control_generated_v312),NV411_v312_hello_due_1(tx_arrival_next=nv_2.tx_arrival_next), dims, e, r, t_min)
                else:
                    if dims.route_mode != 0:
                        wp.atomic_add(nv_2.stats_control_generated_v312, e, 1)
                        _v312_hello_due(NV411_v312_hello_due_0(dsdv_control_enqueued=nv_0.dsdv_control_enqueued,dsdv_control_lost=nv_0.dsdv_control_lost,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_count=nv_0.dsdv_ctrl_count,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,hello_pending=nv_0.hello_pending,hello_rng=nv_0.hello_rng,next_pid=nv_0.next_pid,overflow=nv_0.overflow,route_dist=nv_1.route_dist,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,route_seq=nv_2.route_seq,stats_control_generated_v312=nv_2.stats_control_generated_v312),NV411_v312_hello_due_1(tx_arrival_next=nv_2.tx_arrival_next), dims, e, r, t_min)
                    nv_0.hello_pending[e, r] = wp.uint8(1)
                if dims.route_mode == 0 and dims.neighbor82_v377 == 0:
                    for d in range(dims.n_radio):
                        if nv_1.route_expiry[e, r, d] <= t_min:
                            nv_2.route_hop[e, r, d] = wp.int8(-1)
                            nv_1.route_dist[e, r, d] = wp.int8(127)
                            nv_2.route_mask[e, r, d] = wp.uint32(0)
                            nv_1.route_expiry[e, r, d] = 0
                if dims.upstream_hello_jitter != 0:
                    # Upstream Greedy/DSDV: random.randint(1000, 2000) us each HELLO.
                    # Independent Warp RNG: same range, not Python Mersenne-Twister sequence.
                    next_rng = mac_next_state_v251(nv_0.hello_rng[e, r])
                    nv_0.hello_rng[e, r] = next_rng
                    jitter_us = HELLO_JITTER_MIN_US + int(
                        mac_draw_v251(next_rng) % wp.uint32(HELLO_JITTER_MAX_US - HELLO_JITTER_MIN_US + 1)
                    )
                    nv_0.hello_due[e, r] = t_min + HELLO_INT_US + jitter_us
                else:
                    nv_0.hello_due[e, r] = t_min + HELLO_INT_US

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
    def _barrier3_ack_timeouts_v395(nv_0: NV418_barrier3_ack_timeouts_v395_0,nv_1: NV418_barrier3_ack_timeouts_v395_1,dims:SimDimsV67,e:int,t:int):
        for r in range(dims.n_radio):
            if nv_1.radio_alive[e,r]==wp.uint8(0):continue
            if int(nv_1.state[e,r])==ST_WAIT_ACK and nv_0.deadline[e,r]==t:
                _handle_ack_timeout_v395(NV411_handle_ack_timeout_v395_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,deadline=nv_0.deadline,frozen=nv_0.frozen,next_hop=nv_0.next_hop,now=nv_0.now,overflow=nv_0.overflow,pending_dst=nv_0.pending_dst,pending_entries=nv_0.pending_entries,pending_expiry=nv_0.pending_expiry,pending_seq=nv_0.pending_seq,pending_valid=nv_0.pending_valid,q_count=nv_0.q_count,q_dst=nv_0.q_dst,q_order=nv_0.q_order),NV411_handle_ack_timeout_v395_1(q_seq=nv_0.q_seq,q_src=nv_0.q_src,q_type=nv_0.q_type,q_upstream_ttl=nv_1.q_upstream_ttl,q_used=nv_1.q_used,retries=nv_1.retries,route_dist=nv_1.route_dist,route_expiry=nv_1.route_expiry,route_hop=nv_1.route_hop,route_mask=nv_1.route_mask,source_attempt_count=nv_1.source_attempt_count,source_attempt_expiry=nv_1.source_attempt_expiry,source_attempt_key=nv_1.source_attempt_key,state=nv_1.state,stats_drop=nv_1.stats_drop),NV411_handle_ack_timeout_v395_2(stats_retry=nv_1.stats_retry,wait_ack_deadline=nv_1.wait_ack_deadline,wait_ack_nh=nv_1.wait_ack_nh,wait_ack_pid=nv_1.wait_ack_pid),dims,e,r,t,0)
            if dims.decouple_wait_ack!=0 and nv_1.wait_ack_deadline[e,r]==t:
                _handle_ack_timeout_v395(NV411_handle_ack_timeout_v395_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,deadline=nv_0.deadline,frozen=nv_0.frozen,next_hop=nv_0.next_hop,now=nv_0.now,overflow=nv_0.overflow,pending_dst=nv_0.pending_dst,pending_entries=nv_0.pending_entries,pending_expiry=nv_0.pending_expiry,pending_seq=nv_0.pending_seq,pending_valid=nv_0.pending_valid,q_count=nv_0.q_count,q_dst=nv_0.q_dst,q_order=nv_0.q_order),NV411_handle_ack_timeout_v395_1(q_seq=nv_0.q_seq,q_src=nv_0.q_src,q_type=nv_0.q_type,q_upstream_ttl=nv_1.q_upstream_ttl,q_used=nv_1.q_used,retries=nv_1.retries,route_dist=nv_1.route_dist,route_expiry=nv_1.route_expiry,route_hop=nv_1.route_hop,route_mask=nv_1.route_mask,source_attempt_count=nv_1.source_attempt_count,source_attempt_expiry=nv_1.source_attempt_expiry,source_attempt_key=nv_1.source_attempt_key,state=nv_1.state,stats_drop=nv_1.stats_drop),NV411_handle_ack_timeout_v395_2(stats_retry=nv_1.stats_retry,wait_ack_deadline=nv_1.wait_ack_deadline,wait_ack_nh=nv_1.wait_ack_nh,wait_ack_pid=nv_1.wait_ack_pid),dims,e,r,t,1)

    @wp.func(inline=False)
    def _barrier5_start_tx_v395(nv_0: NV418_barrier5_start_tx_v395_0,nv_1: NV418_barrier5_start_tx_v395_1,nv_2: NV418_barrier5_start_tx_v395_2,nv_3: NV418_barrier5_start_tx_v395_3,nv_4: NV418_barrier5_start_tx_v395_4,dims:SimDimsV67,e:int,t_min:int,
                                 tx_p:float,cca_th:float,noise_w:float,snr_th:float,
                                 ready_mask:wp.uint32):
        for r in range(dims.n_radio):
            if nv_2.radio_alive[e,r]==wp.uint8(0):continue
            if dims.neighbor82_v377!=0 and nv_2.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                if (int(nv_4.state[e,r])==ST_DIFS or int(nv_4.state[e,r])==ST_BACKOFF
                        or int(nv_4.state[e,r])==ST_SIFS):
                    nv_4.state[e,r]=wp.int8(ST_IDLE)
                    nv_0.deadline[e,r]=NEVER_US
                continue  # no TX, no dequeue, no retry, no RF energy
            st=int(nv_4.state[e,r])
            if st == ST_BACKOFF and nv_0.deadline[e, r] == t_min:
                if (ready_mask & (wp.uint32(1) << wp.uint32(r))) == wp.uint32(0):
                    if dims.route_mode==2 and nv_0.backoff_rem[e,r+dims.n_radio]!=0:
                        nv_1.frozen[e,r]=wp.uint8(1)
                        nv_0.backoff_rem[e,r]=0
                        if nv_4.source_listen_poll_due[e,r+dims.n_radio]==NEVER_US:
                            nv_4.source_listen_poll_due[e,r+dims.n_radio]=t_min+dims.slot_us
                    nv_4.state[e, r] = wp.int8(ST_IDLE)
                    nv_0.deadline[e, r] = NEVER_US
                else:
                    # Source Drone.feed_packet() consumes one mixed FIFO.
                    # Preserve enqueue order across DATA and DSDV HELLO;
                    # a MAC retransmit remains attached to its active frame.
                    phys0 = _select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,dsdv_purge_due=nv_0.dsdv_purge_due,frozen=nv_1.frozen,now=nv_1.now,overflow=nv_1.overflow,pending_dst=nv_1.pending_dst,pending_entries=nv_1.pending_entries,pending_expiry=nv_2.pending_expiry,pending_seq=nv_2.pending_seq,pending_valid=nv_2.pending_valid,q_count=nv_2.q_count,q_dst=nv_2.q_dst,q_expiry=nv_2.q_expiry,q_order=nv_2.q_order),NV411_select_routable_slot_v67_1(q_pid=nv_2.q_pid,q_seq=nv_2.q_seq,q_src=nv_2.q_src,q_type=nv_2.q_type,q_upstream_ttl=nv_2.q_upstream_ttl,q_used=nv_2.q_used,retries=nv_2.retries,route_expiry=nv_3.route_expiry,route_hop=nv_3.route_hop,source_attempt_count=nv_3.source_attempt_count,source_attempt_expiry=nv_4.source_attempt_expiry,source_attempt_key=nv_4.source_attempt_key,stats_drop=nv_4.stats_drop,stats_ttl=nv_4.stats_ttl), dims, e, r, t_min) if int(nv_2.q_count[e, r]) > 0 else -1
                    hello_first = _hello_first_v383(nv_0.active_slot,nv_0.dsdv_ctrl_arrival,nv_0.dsdv_ctrl_head,nv_1.hello_pending,nv_2.q_arrival,nv_2.retries,dims,e,r,phys0) != 0
                    if hello_first:
                        nv_0.active_slot[e, r] = wp.int16(-1)
                        pid = int(0)
                        if dims.route_mode == 2:
                            head = int(nv_0.dsdv_ctrl_head[e,r])
                            nv_0.dsdv_purge_due[e,r + 2*dims.n_radio] = nv_0.dsdv_ctrl_ids[e,r,head + DSDV_CTRL_CAP]
                            if dims.neighbor82_v377 != 0:
                                nv_1.hello_dv_seq[e,r,r]=nv_0.dsdv_ctrl_ids[e,r,head+2*DSDV_CTRL_CAP]
                            token = _v315_ctrl_pop(nv_0.dsdv_ctrl_count,nv_0.dsdv_ctrl_head,nv_0.dsdv_ctrl_ids,nv_1.hello_pending,nv_1.overflow, e, r)
                            pid = wp.abs(token)
                            nv_0.dsdv_active_trigger_id[e, r] = token if token > 0 else 0
                            # Source HelloPacket references the sender's route
                            # table; snapshot at TX rather than packet generation.
                            _v315_snapshot_hello(nv_0.active_slot,nv_1.hello_dv_dist,nv_1.hello_dv_hop,nv_1.hello_dv_mask,nv_1.hello_dv_seq,nv_3.route_dist,nv_3.route_hop,nv_3.route_mask,nv_3.route_seq,nv_4.state, dims, e, r)
                        else:
                            nv_1.hello_pending[e, r] = wp.uint8(0)
                            _v315_snapshot_hello(nv_0.active_slot,nv_1.hello_dv_dist,nv_1.hello_dv_hop,nv_1.hello_dv_mask,nv_1.hello_dv_seq,nv_3.route_dist,nv_3.route_hop,nv_3.route_mask,nv_3.route_seq,nv_4.state,dims,e,r)
                            pid = nv_1.next_pid[e]
                            nv_1.next_pid[e] = pid + 1
                        _start_v67(NV418_start_v67_0(ack_power_setting_v392=nv_0.ack_power_setting_v392,active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,data_power_setting=nv_0.data_power_setting,deadline=nv_0.deadline,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,frozen=nv_1.frozen,gain=nv_1.gain,hello_active_at_us=nv_1.hello_active_at_us,hello_active_pose=nv_1.hello_active_pose,hello_active_xyz=nv_1.hello_active_xyz,hello_offer_pose=nv_1.hello_offer_pose),NV418_start_v67_1(hello_pending=nv_1.hello_pending,hello_power_setting=nv_1.hello_power_setting,next_hop=nv_1.next_hop,now=nv_1.now,overflow=nv_1.overflow,q_arrival=nv_2.q_arrival,q_count=nv_2.q_count,q_dst=nv_2.q_dst,q_expiry=nv_2.q_expiry,q_order=nv_2.q_order,q_seq=nv_2.q_seq,q_src=nv_2.q_src,q_type=nv_2.q_type,q_upstream_ttl=nv_2.q_upstream_ttl,q_used=nv_2.q_used,radio_alive=nv_2.radio_alive,retries=nv_2.retries,route_expiry=nv_3.route_expiry),NV418_start_v67_2(route_hop=nv_3.route_hop,route_xyz=nv_3.route_xyz,rx_corrupt=nv_3.rx_corrupt,rx_interf=nv_3.rx_interf,rx_interf_energy=nv_3.rx_interf_energy,rx_interf_inst=nv_3.rx_interf_inst,rx_interf_last_us=nv_3.rx_interf_last_us,rx_lock=nv_3.rx_lock,rx_lock_direct_ack=nv_3.rx_lock_direct_ack,rx_lock_dur_us=nv_3.rx_lock_dur_us,rx_rf_exposure_v383=nv_3.rx_rf_exposure_v383,rx_sig=nv_3.rx_sig,rx_sig_energy=nv_3.rx_sig_energy,source_attempt_count=nv_3.source_attempt_count,source_attempt_expiry=nv_4.source_attempt_expiry,source_attempt_key=nv_4.source_attempt_key,source_listen_poll_due=nv_4.source_listen_poll_due,state=nv_4.state),NV418_start_v67_3(stats_retransmit_started_v393=nv_4.stats_retransmit_started_v393,tx_pkt_id=nv_4.tx_pkt_id,tx_power_current=nv_4.tx_power_current), dims, e, r, NEIGHBOR82_TX_US if dims.neighbor82_v377 != 0 else (HELLO_V89_TX_US if dims.enable_peer_telemetry != 0 else UPSTREAM_HELLO_US), -1, 0, pid, tx_p, cca_th, noise_w, snr_th, ready_mask)
                    elif phys0 >= 0:
                        dst = int(nv_2.q_dst[e, r, phys0])
                        nh = int(nv_3.route_hop[e, r, dst])
                        nv_0.active_slot[e, r] = wp.int16(phys0)
                        dur = E2E_ACK_FRAME_US if int(nv_2.q_type[e, r, phys0]) == PKT_E2E_ACK else (dims.data_header_us + 32 * int(nv_2.q_entries[e, r, phys0]))
                        _start_v67(NV418_start_v67_0(ack_power_setting_v392=nv_0.ack_power_setting_v392,active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,data_power_setting=nv_0.data_power_setting,deadline=nv_0.deadline,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,frozen=nv_1.frozen,gain=nv_1.gain,hello_active_at_us=nv_1.hello_active_at_us,hello_active_pose=nv_1.hello_active_pose,hello_active_xyz=nv_1.hello_active_xyz,hello_offer_pose=nv_1.hello_offer_pose),NV418_start_v67_1(hello_pending=nv_1.hello_pending,hello_power_setting=nv_1.hello_power_setting,next_hop=nv_1.next_hop,now=nv_1.now,overflow=nv_1.overflow,q_arrival=nv_2.q_arrival,q_count=nv_2.q_count,q_dst=nv_2.q_dst,q_expiry=nv_2.q_expiry,q_order=nv_2.q_order,q_seq=nv_2.q_seq,q_src=nv_2.q_src,q_type=nv_2.q_type,q_upstream_ttl=nv_2.q_upstream_ttl,q_used=nv_2.q_used,radio_alive=nv_2.radio_alive,retries=nv_2.retries,route_expiry=nv_3.route_expiry),NV418_start_v67_2(route_hop=nv_3.route_hop,route_xyz=nv_3.route_xyz,rx_corrupt=nv_3.rx_corrupt,rx_interf=nv_3.rx_interf,rx_interf_energy=nv_3.rx_interf_energy,rx_interf_inst=nv_3.rx_interf_inst,rx_interf_last_us=nv_3.rx_interf_last_us,rx_lock=nv_3.rx_lock,rx_lock_direct_ack=nv_3.rx_lock_direct_ack,rx_lock_dur_us=nv_3.rx_lock_dur_us,rx_rf_exposure_v383=nv_3.rx_rf_exposure_v383,rx_sig=nv_3.rx_sig,rx_sig_energy=nv_3.rx_sig_energy,source_attempt_count=nv_3.source_attempt_count,source_attempt_expiry=nv_4.source_attempt_expiry,source_attempt_key=nv_4.source_attempt_key,source_listen_poll_due=nv_4.source_listen_poll_due,state=nv_4.state),NV418_start_v67_3(stats_retransmit_started_v393=nv_4.stats_retransmit_started_v393,tx_pkt_id=nv_4.tx_pkt_id,tx_power_current=nv_4.tx_power_current), dims, e, r, dur, nh, 0, int(nv_2.q_pid[e, r, phys0]), tx_p, cca_th, noise_w, snr_th, ready_mask)
                    else:
                        nv_4.state[e, r] = wp.int8(ST_IDLE)
                        nv_0.deadline[e, r] = NEVER_US
            elif st == ST_SIFS and nv_0.deadline[e, r] == t_min:
                _start_v67(NV418_start_v67_0(ack_power_setting_v392=nv_0.ack_power_setting_v392,active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,data_power_setting=nv_0.data_power_setting,deadline=nv_0.deadline,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,frozen=nv_1.frozen,gain=nv_1.gain,hello_active_at_us=nv_1.hello_active_at_us,hello_active_pose=nv_1.hello_active_pose,hello_active_xyz=nv_1.hello_active_xyz,hello_offer_pose=nv_1.hello_offer_pose),NV418_start_v67_1(hello_pending=nv_1.hello_pending,hello_power_setting=nv_1.hello_power_setting,next_hop=nv_1.next_hop,now=nv_1.now,overflow=nv_1.overflow,q_arrival=nv_2.q_arrival,q_count=nv_2.q_count,q_dst=nv_2.q_dst,q_expiry=nv_2.q_expiry,q_order=nv_2.q_order,q_seq=nv_2.q_seq,q_src=nv_2.q_src,q_type=nv_2.q_type,q_upstream_ttl=nv_2.q_upstream_ttl,q_used=nv_2.q_used,radio_alive=nv_2.radio_alive,retries=nv_2.retries,route_expiry=nv_3.route_expiry),NV418_start_v67_2(route_hop=nv_3.route_hop,route_xyz=nv_3.route_xyz,rx_corrupt=nv_3.rx_corrupt,rx_interf=nv_3.rx_interf,rx_interf_energy=nv_3.rx_interf_energy,rx_interf_inst=nv_3.rx_interf_inst,rx_interf_last_us=nv_3.rx_interf_last_us,rx_lock=nv_3.rx_lock,rx_lock_direct_ack=nv_3.rx_lock_direct_ack,rx_lock_dur_us=nv_3.rx_lock_dur_us,rx_rf_exposure_v383=nv_3.rx_rf_exposure_v383,rx_sig=nv_3.rx_sig,rx_sig_energy=nv_3.rx_sig_energy,source_attempt_count=nv_3.source_attempt_count,source_attempt_expiry=nv_4.source_attempt_expiry,source_attempt_key=nv_4.source_attempt_key,source_listen_poll_due=nv_4.source_listen_poll_due,state=nv_4.state),NV418_start_v67_3(stats_retransmit_started_v393=nv_4.stats_retransmit_started_v393,tx_pkt_id=nv_4.tx_pkt_id,tx_power_current=nv_4.tx_power_current), dims, e, r, TX_MAC_ACK_US, int(nv_0.ack_dst[e, r]), 1, int(nv_0.ack_pid[e, r]), tx_p, cca_th, noise_w, snr_th, ready_mask)
            if nv_1.overflow[e]!=wp.uint8(0):return
            if int(nv_4.state[e,r])==ST_TX or int(nv_4.state[e,r])==ST_TX_ACK:
                nv_1.frozen[e,r]=wp.uint8(0)
                nv_0.backoff_rem[e,r]=0
                nv_0.backoff_rem[e,r+dims.n_radio]=0
        # Direct hop-ACK sidecars start only AFTER main TX contenders share one ready_mask.
        if dims.route_mode==2:
            for r in range(dims.n_radio):
                if nv_2.radio_alive[e,r]==wp.uint8(0):continue
                if dims.neighbor82_v377!=0 and nv_2.radio_in_blackout_v396[e,r]!=wp.uint8(0):
                    continue
                for ack_k in range(SOURCE_PHY_ACK_CAP):
                    if nv_0.direct_ack_due[e,r+ack_k*dims.n_radio]==t_min:
                        _v316_start_source_direct_ack(NV418_v316_start_source_direct_ack_0(ack_power_setting_v392=nv_0.ack_power_setting_v392,active_slot=nv_0.active_slot,backoff_rem=nv_0.backoff_rem,deadline=nv_0.deadline,direct_ack_dst=nv_0.direct_ack_dst,direct_ack_due=nv_0.direct_ack_due,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,frozen=nv_1.frozen,gain=nv_1.gain,hello_pending=nv_1.hello_pending,now=nv_1.now,q_arrival=nv_2.q_arrival),NV418_v316_start_source_direct_ack_1(q_count=nv_2.q_count,q_dst=nv_2.q_dst,q_expiry=nv_2.q_expiry,q_order=nv_2.q_order,q_type=nv_2.q_type,q_used=nv_2.q_used,radio_alive=nv_2.radio_alive,retries=nv_2.retries,route_expiry=nv_3.route_expiry,route_hop=nv_3.route_hop,rx_corrupt=nv_3.rx_corrupt,rx_interf=nv_3.rx_interf,rx_interf_energy=nv_3.rx_interf_energy,rx_interf_inst=nv_3.rx_interf_inst,rx_interf_last_us=nv_3.rx_interf_last_us,rx_lock=nv_3.rx_lock,rx_lock_direct_ack=nv_3.rx_lock_direct_ack,rx_lock_dur_us=nv_3.rx_lock_dur_us),NV418_v316_start_source_direct_ack_2(rx_rf_exposure_v383=nv_3.rx_rf_exposure_v383,rx_sig=nv_3.rx_sig,rx_sig_energy=nv_3.rx_sig_energy,source_listen_poll_due=nv_4.source_listen_poll_due,state=nv_4.state),dims,e,r,ack_k,tx_p,cca_th,noise_w,snr_th,ready_mask)
                        if nv_1.overflow[e]!=wp.uint8(0):return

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
