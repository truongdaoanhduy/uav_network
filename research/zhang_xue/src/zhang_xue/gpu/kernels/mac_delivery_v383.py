"""v6.7/v7.1 Parameterized Warp MAC Device Functions (Zero-Copy FIFO, Data-Mule, UavNetSim PHY)."""
from __future__ import annotations
from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383
from .frame_rf_v383 import _v337_main_tx_w
from .source_overlap_v383 import _source_overlap_energy_v319, _source_frame_sinr_v319

from .pdr_v251 import pdr_receive_v251, pdr_receive_source_v329

from zhang_xue.gpu.state_v67 import (
    HAS_WARP,
    HELLO_V89_TX_US,
    E2E_ACK_FRAME_US,
    NEVER_US,
    PKT_DATA,
    PKT_E2E_ACK,
    PKT_TTL_US,
    SOURCE_ATTEMPT_CAP,
    V329_DELIVERED_WORDS,
    SOURCE_PHY_ACK_CAP,
    DSDV_CTRL_CAP,
    SOURCE_CH_0, SOURCE_CH_1, SOURCE_CH_2,
    SOURCE_CHANNEL_OVERLAP_LIMIT,
    ROUTE_TTL_US,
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
    from zhang_xue.gpu.network_view_v418_handle_hello_v67 import NV418_handle_hello_v67_0,NV418_handle_hello_v67_1
    from zhang_xue.gpu.network_view_v418_deliver_data_v67 import NV418_deliver_data_v67_0,NV418_deliver_data_v67_1,NV418_deliver_data_v67_2,NV418_deliver_data_v67_3
    from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
    from zhang_xue.gpu.network_view_v411_v312_handle_hello import NV411_v312_handle_hello_0,NV411_v312_handle_hello_1,NV411_v312_handle_hello_2
    from zhang_xue.gpu.kernels.mac_rng_v251 import mac_draw_v251, mac_next_state_v251
    from zhang_xue.gpu.kernels.routing_v312 import _v312_handle_hello

    from .mac_storage_v383 import _queued_app_ack_slot_v389
    from .mac_storage_v383 import (_rand_slot_v67, _channel_next_v323, _channel_overlaps_v323, _qpush_v67, _qpop_pos_v67, _promote_pos_v67, _dedup_seen_v67, _v329_exact_delivered, _source_attempt_bucket_v318)

    @wp.func
    def _handle_hello_v67(nv_0: NV418_handle_hello_v67_0,nv_1: NV418_handle_hello_v67_1, dims: SimDimsV67, e: int, rx: int, tx: int):
        if dims.neighbor82_v377 != 0:
            # Neighbor validity gates BOTH the route and its telemetry snapshot.
            _v312_handle_hello(NV411_v312_handle_hello_0(dsdv_active_trigger_id=nv_0.dsdv_active_trigger_id,dsdv_control_enqueued=nv_0.dsdv_control_enqueued,dsdv_control_lost=nv_0.dsdv_control_lost,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_count=nv_0.dsdv_ctrl_count,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_last_nh=nv_0.dsdv_last_nh,dsdv_seen_ids=nv_0.dsdv_seen_ids,dsdv_trigger_rebroadcast=nv_0.dsdv_trigger_rebroadcast,dsdv_trigger_rx=nv_0.dsdv_trigger_rx,hello_active_at_us=nv_0.hello_active_at_us,hello_active_pose=nv_0.hello_active_pose,hello_active_xyz=nv_0.hello_active_xyz,hello_dv_dist=nv_0.hello_dv_dist),NV411_v312_handle_hello_1(hello_dv_seq=nv_0.hello_dv_seq,hello_pending=nv_1.hello_pending,hello_rng=nv_1.hello_rng,hello_rx_at_us=nv_1.hello_rx_at_us,hello_rx_pose=nv_1.hello_rx_pose,hello_rx_xyz=nv_1.hello_rx_xyz,now=nv_1.now,overflow=nv_1.overflow,radio_alive=nv_1.radio_alive,route_dist=nv_1.route_dist,route_expiry=nv_1.route_expiry,route_hop=nv_1.route_hop,route_mask=nv_1.route_mask,route_seq=nv_1.route_seq,route_xyz=nv_1.route_xyz),NV411_v312_handle_hello_2(stats_control_generated_v312=nv_1.stats_control_generated_v312,tx_arrival_next=nv_1.tx_arrival_next),dims,e,rx,tx)
            return
        if dims.route_mode != 0:
            # Source DSDV route processing and the project-specific 20B pose
            # extension must BOTH commit after the SAME successful RF decode.
            # DSDV-only HELLO routing previously returned before updating
            # the receiver-local actor cache (a real V313 regression).
            if dims.enable_peer_telemetry != 0 and nv_0.hello_active_at_us[e, tx] >= 0:
                nv_1.hello_rx_at_us[e,rx,tx]=nv_1.now[e]
                for k in range(4):
                    nv_1.hello_rx_pose[e, rx, tx, k] = nv_0.hello_active_pose[e, tx, k]
            _v312_handle_hello(NV411_v312_handle_hello_0(dsdv_active_trigger_id=nv_0.dsdv_active_trigger_id,dsdv_control_enqueued=nv_0.dsdv_control_enqueued,dsdv_control_lost=nv_0.dsdv_control_lost,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_count=nv_0.dsdv_ctrl_count,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_last_nh=nv_0.dsdv_last_nh,dsdv_seen_ids=nv_0.dsdv_seen_ids,dsdv_trigger_rebroadcast=nv_0.dsdv_trigger_rebroadcast,dsdv_trigger_rx=nv_0.dsdv_trigger_rx,hello_active_at_us=nv_0.hello_active_at_us,hello_active_pose=nv_0.hello_active_pose,hello_active_xyz=nv_0.hello_active_xyz,hello_dv_dist=nv_0.hello_dv_dist),NV411_v312_handle_hello_1(hello_dv_seq=nv_0.hello_dv_seq,hello_pending=nv_1.hello_pending,hello_rng=nv_1.hello_rng,hello_rx_at_us=nv_1.hello_rx_at_us,hello_rx_pose=nv_1.hello_rx_pose,hello_rx_xyz=nv_1.hello_rx_xyz,now=nv_1.now,overflow=nv_1.overflow,radio_alive=nv_1.radio_alive,route_dist=nv_1.route_dist,route_expiry=nv_1.route_expiry,route_hop=nv_1.route_hop,route_mask=nv_1.route_mask,route_seq=nv_1.route_seq,route_xyz=nv_1.route_xyz),NV411_v312_handle_hello_2(stats_control_generated_v312=nv_1.stats_control_generated_v312,tx_arrival_next=nv_1.tx_arrival_next), dims, e, rx, tx)
            return
        exp = nv_1.now[e] + ROUTE_TTL_US
        # Receiver sees only telemetry decoded in this successful RF HELLO.
        # Do not read global peer truth from position buffers.
        if dims.enable_peer_telemetry != 0 and nv_0.hello_active_at_us[e, tx] >= 0:
            nv_1.hello_rx_at_us[e,rx,tx]=nv_1.now[e]
            for k in range(4):
                nv_1.hello_rx_pose[e, rx, tx, k] = nv_0.hello_active_pose[e, tx, k]
        nv_1.route_hop[e, rx, tx] = wp.int8(tx)
        nv_1.route_dist[e, rx, tx] = wp.int8(1)
        nv_1.route_mask[e, rx, tx] = (wp.uint32(1) << wp.uint32(rx)) | (wp.uint32(1) << wp.uint32(tx))
        nv_1.route_expiry[e, rx, tx] = exp
        for dst in range(dims.n_radio):
            if dst == rx or dst == tx:
                continue
            if int(nv_0.hello_dv_hop[e, tx, dst]) < 0:
                if int(nv_1.route_hop[e, rx, dst]) == tx:
                    nv_1.route_hop[e, rx, dst] = wp.int8(-1)
                    nv_1.route_expiry[e, rx, dst] = 0
                continue
            pm = nv_0.hello_dv_mask[e, tx, dst]
            if (pm & (wp.uint32(1) << wp.uint32(rx))) != wp.uint32(0):
                if int(nv_1.route_hop[e, rx, dst]) == tx:
                    nv_1.route_hop[e, rx, dst] = wp.int8(-1)
                    nv_1.route_expiry[e, rx, dst] = 0
                continue
            ch = int(nv_0.hello_dv_dist[e, tx, dst]) + 1
            if ch > dims.max_hops:
                # A current next-hop must revoke its now overlong path.
                # Keeping it until the old expiry would route into a dead end.
                if int(nv_1.route_hop[e, rx, dst]) == tx:
                    nv_1.route_hop[e, rx, dst] = wp.int8(-1)
                    nv_1.route_expiry[e, rx, dst] = 0
                continue
            rh = int(nv_1.route_hop[e, rx, dst])
            if rh < 0 or nv_1.route_expiry[e, rx, dst] <= nv_1.now[e] or ch < int(nv_1.route_dist[e, rx, dst]) or rh == tx:
                nv_1.route_hop[e, rx, dst] = wp.int8(tx)
                nv_1.route_dist[e, rx, dst] = wp.int8(ch)
                nv_1.route_mask[e, rx, dst] = (pm | (wp.uint32(1) << wp.uint32(rx))) & dims.node_mask_all
                nv_1.route_expiry[e, rx, dst] = exp

    @wp.func
    def _deliver_data_v67(nv_0: NV418_deliver_data_v67_0,nv_1: NV418_deliver_data_v67_1,nv_2: NV418_deliver_data_v67_2,nv_3: NV418_deliver_data_v67_3, dims: SimDimsV67, e: int, rx: int, tx_node: int, slot: int, src: int, seq: int,queue_owner_pid:int=0):
        if dims.enable_pdr_audit != 0 and rx == dims.gcs_id and 0 <= src and src < dims.n_uav:
            if dims.route_mode == 2:
                pdr_receive_source_v329(nv_1.now,nv_1.pdr_cohort_v308_enabled,nv_1.pdr_expiry,nv_1.pdr_expiry_v308,nv_1.pdr_gcs_received,nv_1.pdr_invalid,nv_1.pdr_offer_idx,nv_1.pdr_seq,nv_1.pdr_seq_v308, e, src, seq, nv_2.q_expiry[e, tx_node, slot] - nv_2.q_expiry[e,tx_node,slot+3*dims.q_cap])
            else:
                pdr_receive_v251(nv_1.now,nv_1.pdr_cohort_v308_enabled,nv_1.pdr_expiry,nv_1.pdr_expiry_v308,nv_1.pdr_gcs_received,nv_1.pdr_invalid,nv_1.pdr_offer_idx,nv_1.pdr_seq,nv_1.pdr_seq_v308, e, src, seq, nv_2.q_expiry[e, tx_node, slot] - nv_2.q_expiry[e,tx_node,slot+3*dims.q_cap])
        is_dup = (_v329_exact_delivered(nv_0.dsdv_delivered_bitmap,nv_1.overflow, e, rx, src, seq) if dims.route_mode == 2
                  else _dedup_seen_v67(nv_0.delivered_seq, nv_0.delivered_ptr, e, rx, src, seq))
        if is_dup == 0:
            # Pinned Metrics.datapacket_arrived is destination-independent;
            # count any unique DATA delivery in an explicit source traffic run.
            if nv_3.source_bench_enabled[e] != wp.uint8(0) and dims.route_mode == 2:
                wp.atomic_add(nv_2.source_bench_delivered, e, 1)
            if rx == dims.gcs_id:
                wp.atomic_add(nv_3.stats_gcs, e, 1)
                if dims.route_mode != 0:
                    # Each unique GCS arrival: use the packet's original birth
                    # time from immutable TTL. The source UavNetSim metrics
                    # records received creation_time and packet_length (bits).
                    expiry = nv_2.q_expiry[e, tx_node, slot] - nv_2.q_expiry[e,tx_node,slot+3*dims.q_cap]
                    age = wp.max(0, nv_1.now[e] - (expiry - PKT_TTL_US))
                    bits = dims.data_header_us * 2 + 64 * int(nv_2.q_entries[e, tx_node, slot])
                    wp.atomic_add(nv_3.stats_gcs_delivery_delay_us_v312, e, wp.int64(age))
                    wp.atomic_add(nv_3.stats_gcs_delivery_bits_v312, e, wp.int64(bits))
                    # UavNetSim Metrics.average_hops uses Packet.get_current_ttl():
                    # MAC retries count too, unlike pure relay-hop metrics.
                    wp.atomic_add(nv_3.stats_gcs_hops_v312, e, wp.int64(int(nv_2.q_upstream_ttl[e, tx_node, slot])))
            else:
                wp.atomic_add(nv_3.stats_peer, e, 1)
            # The caller saved tx_node before clearing rx_lock; never index with -1.
            ent = int(nv_2.q_entries[e, tx_node, slot])
            rx_now_s = float(wp.max(0, nv_1.now[e] - nv_1.mission_epoch_us[e])) * 1.0e-6
            for k in range(dims.k_entries):
                if k >= ent:
                    break
                w0 = nv_2.q_word0[e, tx_node, slot, k]
                w1 = nv_2.q_word1[e, tx_node, slot, k]
                if dims.scalable_wire == 0:
                    org = int(w0 & wp.uint32(0x7))
                    cid = int((w0 >> wp.uint32(3)) & wp.uint32(0x1FF))
                    gen = int((w0 >> wp.uint32(12)) & wp.uint32(0xFFFFF))
                else:
                    org = int(w0 & wp.uint32(0x1F))
                    cid = int((w0 >> wp.uint32(5)) & wp.uint32(0xFFF))
                    gen = int((w0 >> wp.uint32(17)) & wp.uint32(0x7FFF))
                np_v = wp.uint16(w1 & wp.uint32(0xFFFF))
                nn_v = wp.uint16((w1 >> wp.uint32(16)) & wp.uint32(0xFFFF))
                if org >= dims.n_uav or cid >= dims.num_cells:
                    continue
                if gen > 32767:
                    gen = 32767
                old_g = int(nv_0.ledger_gen[e, rx, org, cid])
                old_pos = int(nv_0.ledger_pos[e, rx, org, cid])
                old_neg = int(nv_0.ledger_neg[e, rx, org, cid])
                new_info = int(0)
                if dims.aoi_ewma != 0:
                    if gen > old_g:
                        # New packet timestamp alone is not new DS evidence:
                        # avoid paying novelty when both EWMA counts stay equal.
                        new_info = 1 if (int(np_v)>old_pos or int(nn_v)>old_neg) else 0
                        nv_0.ledger_pos[e, rx, org, cid] = np_v
                        nv_0.ledger_neg[e, rx, org, cid] = nn_v
                        nv_0.ledger_gen[e, rx, org, cid] = wp.int16(gen)
                        nv_0.ledger_rx_age_s[e, rx, org, cid] = wp.max(0.0, rx_now_s - float(gen))
                else:
                    new_p=int(np_v)>old_pos
                    new_n=int(nn_v)>old_neg
                    if new_p or new_n:
                        new_info=1
                        if new_p:
                            nv_0.ledger_pos[e,rx,org,cid]=np_v
                        if new_n:
                            nv_0.ledger_neg[e,rx,org,cid]=nn_v
                        if gen>old_g or old_g<0:
                            nv_0.ledger_gen[e,rx,org,cid]=wp.int16(gen)
                            nv_0.ledger_rx_age_s[e,rx,org,cid]=wp.max(0.0,rx_now_s-float(gen))
                # Accepted generation is novel even if EWMA decay lowered count.
                if new_info!=0:
                    if rx==dims.gcs_id:
                        wp.atomic_add(nv_0.gcs_novel_evidence_v362,e,1)
                    else:
                        wp.atomic_add(nv_1.peer_novel_evidence_v364,e,1)
                    unit=256 if dims.aoi_ewma!=0 else 1
                    sat=8*unit
                    cand_p=wp.min(sat,int(np_v))
                    cand_n=wp.min(sat,int(nn_v))
                    gain_p=int(0)
                    gain_n=int(0)
                    if rx==dims.gcs_id:
                        hwm_p=int(nv_0.gcs_max_pos_hwm[e,cid])
                        hwm_n=int(nv_0.gcs_max_neg_hwm[e,cid])
                        gain_p=wp.max(0,cand_p-hwm_p)
                        gain_n=wp.max(0,cand_n-hwm_n)
                        if gain_p>0:
                            nv_0.gcs_max_pos_hwm[e,cid]=wp.uint16(cand_p)
                        if gain_n>0:
                            nv_0.gcs_max_neg_hwm[e,cid]=wp.uint16(cand_n)
                    else:
                        prev_p=old_pos
                        prev_n=old_neg
                        for other in range(dims.n_uav):
                            if other!=org and int(nv_0.ledger_gen[e,rx,other,cid])>=0:
                                prev_p=wp.max(prev_p,int(nv_0.ledger_pos[e,rx,other,cid]))
                                prev_n=wp.max(prev_n,int(nv_0.ledger_neg[e,rx,other,cid]))
                        gain_p=wp.max(0,cand_p-wp.min(sat,prev_p))
                        gain_n=wp.max(0,cand_n-wp.min(sat,prev_n))
                    gain_raw=gain_p+gain_n
                    # Round only after accounting sub-count increments;
                    # never award 256 raw UQ8.8 units as 256 observations.
                    gain_counts=(gain_raw+128)//256 if dims.aoi_ewma!=0 else gain_raw
                    if gain_counts>0:
                        if rx==dims.gcs_id:
                            wp.atomic_add(nv_0.gcs_max_gain_v364,e,gain_counts)
                        else:
                            wp.atomic_add(nv_1.peer_max_gain_v364,e,gain_counts)
                if rx == dims.gcs_id:
                    if new_info!=0:
                        nv_0.gcs_trigger_gen[e,cid]=wp.int16(gen)
                        nv_0.gcs_trigger_rx_us[e,cid]=nv_1.now[e]
                    latest = int(nv_0.gcs_latest[e, cid])
                    # Keep generation and receive time paired for the freshest
                    # cell sample. Another origin's older, novel evidence can
                    # improve DS belief without refreshing this AoI pair.
                    if gen > latest or (gen == latest and new_info != 0):
                        nv_0.gcs_latest[e, cid] = wp.int16(gen)
                        nv_0.gcs_last_rx_us[e, cid] = nv_1.now[e]
        if (nv_3.source_bench_enabled[e] == wp.uint8(0)
                and _queued_app_ack_slot_v389(nv_0.active_slot,nv_1.now,nv_2.q_count,nv_2.q_dst,nv_2.q_expiry,nv_2.q_order,nv_2.q_seq,nv_2.q_src,nv_2.q_type,nv_2.q_used, dims, e, rx, rx, src, seq) < 0):
            # Pinned UavNetSim only sends a hop-level AckPacket, handled
            # separately by _v324_enqueue_source_phy_ack. It does NOT send
            # the project's additional DS end-to-end application ACK.
            pid = nv_1.next_pid[e]
            nv_1.next_pid[e] = pid + 1
            _qpush_v67(NV411_qpush_v67_0(active_slot=nv_0.active_slot,frozen=nv_0.frozen,hello_rng=nv_0.hello_rng,now=nv_1.now,pdr_cohort_v308_enabled=nv_1.pdr_cohort_v308_enabled,pdr_expiry=nv_1.pdr_expiry,pdr_expiry_v308=nv_1.pdr_expiry_v308,pdr_offer_idx=nv_1.pdr_offer_idx,pdr_seq=nv_1.pdr_seq,pdr_seq_v308=nv_1.pdr_seq_v308,pending_dst=nv_1.pending_dst,pending_entries=nv_1.pending_entries,pending_expiry=nv_1.pending_expiry,pending_seq=nv_1.pending_seq,pending_valid=nv_2.pending_valid),NV411_qpush_v67_1(q_arrival=nv_2.q_arrival,q_count=nv_2.q_count,q_dst=nv_2.q_dst,q_entries=nv_2.q_entries,q_expiry=nv_2.q_expiry,q_hops=nv_2.q_hops,q_order=nv_2.q_order,q_pid=nv_2.q_pid,q_seq=nv_2.q_seq,q_src=nv_2.q_src,q_type=nv_2.q_type,q_upstream_ttl=nv_2.q_upstream_ttl,q_used=nv_2.q_used,q_visited=nv_2.q_visited,state=nv_3.state),NV411_qpush_v67_2(stats_drop=nv_3.stats_drop,tx_arrival_next=nv_3.tx_arrival_next), dims, e, rx, PKT_E2E_ACK, pid, rx, src, seq, wp.min(NEVER_US-1,nv_1.now[e] + PKT_TTL_US), wp.uint32(1) << wp.uint32(rx), 0, 0,queue_owner_pid)

    @wp.func
    def _deliver_e2e_ack_v67(nb_ack_origin_gen: wp.array4d(dtype=wp.int16),nb_delivered_ack_ptr: wp.array3d(dtype=wp.uint8),nb_delivered_ack_seq: wp.array4d(dtype=wp.int32),nb_now: wp.array(dtype=wp.int32),nb_pending_dst: wp.array3d(dtype=wp.int8),nb_pending_entries: wp.array3d(dtype=wp.uint8),nb_pending_expiry: wp.array3d(dtype=wp.int32),nb_pending_seq: wp.array3d(dtype=wp.int32),nb_pending_valid: wp.array3d(dtype=wp.uint8),nb_pending_word0: wp.array4d(dtype=wp.uint32),nb_stats_e2e: wp.array(dtype=wp.int32), dims: SimDimsV67, e: int, rx: int, src: int, seq: int):
        # Project-only application ACK (not the source UavNetSim hop AckPacket).
        # V326: Do not count or remember an unowned/wrong-destination/late ACK.
        # Previously stats_e2e was incremented BEFORE checking pending, so a
        # stray ACK could make delivery metrics claim success without a DATA
        # snapshot. Source DSDV hop ACK does not authorize DS watermark updates.
        if rx < 0 or rx >= dims.n_uav or src < 0 or src >= dims.n_radio:
            return
        for p in range(dims.p_cap):
            if (nb_pending_valid[e, rx, p] != wp.uint8(0)
                    and nb_pending_expiry[e, rx, p] > nb_now[e]
                    and nb_pending_seq[e, rx, p] == seq
                    and int(nb_pending_dst[e, rx, p]) == src):
                if _dedup_seen_v67(nb_delivered_ack_seq, nb_delivered_ack_ptr, e, rx, src, seq) != 0:
                    return
                wp.atomic_add(nb_stats_e2e, e, 1)
                # The E2E ACK source must be the DATA's intended destination;
                # sequence numbers alone are insufficient across destinations.
                dst = int(nb_pending_dst[e, rx, p])
                ent = int(nb_pending_entries[e, rx, p])
                for k in range(dims.k_entries):
                    if k >= ent:
                        break
                    w0 = nb_pending_word0[e, rx, p, k]
                    if dims.scalable_wire == 0:
                        org = int(w0 & wp.uint32(0x7))
                        cid = int((w0 >> wp.uint32(3)) & wp.uint32(0x1FF))
                        gen = int((w0 >> wp.uint32(12)) & wp.uint32(0xFFFFF))
                    else:
                        org = int(w0 & wp.uint32(0x1F))
                        cid = int((w0 >> wp.uint32(5)) & wp.uint32(0xFFF))
                        gen = int((w0 >> wp.uint32(17)) & wp.uint32(0x7FFF))
                    if org >= dims.n_uav or cid >= dims.num_cells:
                        continue
                    if gen > 32767:
                        gen = 32767
                    idx = org * dims.num_cells + cid
                    if gen > int(nb_ack_origin_gen[e, rx, dst, idx]):
                        nb_ack_origin_gen[e, rx, dst, idx] = wp.int16(gen)
                nb_pending_valid[e, rx, p] = wp.uint8(0)
                break
