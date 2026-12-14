"""V79 Warp GPU masked CSMA/CA warmup, selective reset, and observation kernels."""
from __future__ import annotations

from zhang_xue.gpu.kernels.events_v67 import _step_v67_lane
from zhang_xue.gpu.kernels.mission_v79_kernels import GRID, N_UAV, NUM_CELLS, _fuse_uq88_v364, _mix_seed_v103
from zhang_xue.gpu.kernels.phy_v67 import _in_blackout_v67
from zhang_xue.gpu.kernels.rect_geometry_v234 import _segment_hits_rect_xy_v234
from zhang_xue.gpu.state_v67 import (
    HAS_WARP,
    NetworkBuffersV67, SimDimsV67, wp,
)

if HAS_WARP:
    from zhang_xue.gpu.network_view_v418_step_v67_lane import NV418_step_v67_lane_0,NV418_step_v67_lane_1,NV418_step_v67_lane_2,NV418_step_v67_lane_3,NV418_step_v67_lane_4,NV418_step_v67_lane_5,NV418_step_v67_lane_6,NV418_step_v67_lane_7,NV418_step_v67_lane_8
    # No Warp Tape/backward pass is used for mission reset and observations.
    # Keep forward math unchanged while omitting unused CUDA adjoint code.
    wp.set_module_options({"enable_backward": False})
    from .mission_rng_v249 import _mission_seed_salt_v249, _target_rank_v249

    # This one kernel includes the full MAC event-loop dependency graph.
    # Isolate it from lightweight mission reset/observation CUDA modules.
    @wp.kernel(module="unique", module_options={"enable_backward": False})
    def step_v67_masked(
        s: NetworkBuffersV67, dims: SimDimsV67, active_mask: wp.array(dtype=wp.uint8),
        dur_us: int, max_ev: int, tx_p: float, cca_th: float, noise_w: float, snr_th: float,
    ):
        """Run CSMA/CA event loop ONLY for worlds where active_mask[e] != 0."""
        e = wp.tid()
        if active_mask[e] == wp.uint8(0):
            return
        _step_v67_lane(e, NV418_step_v67_lane_0(ack_dst=s.ack_dst,ack_extra_energy_j_v392=s.ack_extra_energy_j_v392,ack_origin_gen=s.ack_origin_gen,ack_pid=s.ack_pid,ack_power_setting_v392=s.ack_power_setting_v392,active_slot=s.active_slot,backoff_rem=s.backoff_rem,data_extra_energy_j=s.data_extra_energy_j,data_power_setting=s.data_power_setting,data_tx_airtime_us=s.data_tx_airtime_us,deadline=s.deadline,delivered_ack_ptr=s.delivered_ack_ptr,delivered_ack_seq=s.delivered_ack_seq,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,direct_ack_dst=s.direct_ack_dst,direct_ack_due=s.direct_ack_due,direct_ack_end=s.direct_ack_end),NV418_step_v67_lane_1(direct_ack_pid=s.direct_ack_pid,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_last_nh=s.dsdv_last_nh,dsdv_purge_due=s.dsdv_purge_due,dsdv_seen_ids=s.dsdv_seen_ids,dsdv_trigger_generated=s.dsdv_trigger_generated,dsdv_trigger_rebroadcast=s.dsdv_trigger_rebroadcast,dsdv_trigger_rx=s.dsdv_trigger_rx,event_count=s.event_count),NV418_step_v67_lane_2(frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_due=s.hello_due,hello_dv_dist=s.hello_dv_dist,hello_dv_hop=s.hello_dv_hop,hello_dv_mask=s.hello_dv_mask),NV418_step_v67_lane_3(hello_dv_seq=s.hello_dv_seq,hello_extra_energy_j=s.hello_extra_energy_j,hello_offer_pose=s.hello_offer_pose,hello_pending=s.hello_pending,hello_power_setting=s.hello_power_setting,hello_rng=s.hello_rng,hello_rx_at_us=s.hello_rx_at_us,hello_rx_pose=s.hello_rx_pose,hello_rx_xyz=s.hello_rx_xyz,hello_tx_airtime_us=s.hello_tx_airtime_us,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s,mission_epoch_us=s.mission_epoch_us,next_hop=s.next_hop,next_pid=s.next_pid,now=s.now),NV418_step_v67_lane_4(overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,pending_word0=s.pending_word0,q_arrival=s.q_arrival),NV418_step_v67_lane_5(q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,received_pid=s.received_pid),NV418_step_v67_lane_6(received_ptr=s.received_ptr,retries=s.retries,rng=s.rng,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz,rx_corrupt=s.rx_corrupt,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us),NV418_step_v67_lane_7(rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_bench_delivered=s.source_bench_delivered,source_bench_enabled=s.source_bench_enabled,source_direct_ack_last_sinr_db=s.source_direct_ack_last_sinr_db,source_direct_ack_phy_fail=s.source_direct_ack_phy_fail,source_direct_ack_phy_ok=s.source_direct_ack_phy_ok,source_listen_poll_due=s.source_listen_poll_due,state=s.state,stats_control_generated_v312=s.stats_control_generated_v312,stats_drop=s.stats_drop,stats_e2e=s.stats_e2e,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312),NV418_step_v67_lane_8(stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_loop=s.stats_loop,stats_mac_ack=s.stats_mac_ack,stats_peer=s.stats_peer,stats_retransmit_started_v393=s.stats_retransmit_started_v393,stats_retry=s.stats_retry,stats_ttl=s.stats_ttl,tx_airtime=s.tx_airtime,tx_arrival_next=s.tx_arrival_next,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,wait_ack_deadline=s.wait_ack_deadline,wait_ack_nh=s.wait_ack_nh,wait_ack_pid=s.wait_ack_pid), dims, dur_us, max_ev, tx_p, cca_th, noise_w, snr_th)

    @wp.kernel
    def _reset_world_v79(
        pos: wp.array3d(dtype=wp.float32), vel: wp.array3d(dtype=wp.float32),
        energy: wp.array2d(dtype=wp.float32), energy_comp: wp.array2d(dtype=wp.float32),
        truth: wp.array2d(dtype=wp.uint8), u_prev: wp.array2d(dtype=wp.float32),
        gcs_tp: wp.array2d(dtype=wp.uint8), gcs_tp_active: wp.array2d(dtype=wp.uint8),
        gcs_tp_drops: wp.array(dtype=wp.int32),
        gcs_fp: wp.array2d(dtype=wp.uint8), gcs_fp_ever: wp.array2d(dtype=wp.uint8),
        ep_step: wp.array(dtype=wp.int32), ep_id: wp.array(dtype=wp.int32),
        done: wp.array(dtype=wp.uint8), terminated: wp.array(dtype=wp.uint8),
        truncated: wp.array(dtype=wp.uint8), failed: wp.array(dtype=wp.uint8),
        unsafe_mask: wp.array2d(dtype=wp.uint8), reward: wp.array(dtype=wp.float32),
        intervention: wp.array(dtype=wp.float32), pos_xy: wp.array3d(dtype=wp.float32),
        legal: wp.array(dtype=wp.int32), legal_size: int, n_targets: int,
        buildings: wp.array2d(dtype=wp.float32), n_b: int, b_stride: int, random_geometry: int,
        target_legal_mask: wp.array2d(dtype=wp.uint8),
        target_reservoir: wp.array2d(dtype=wp.int32),
        target_exclusion_m: float, scene_v240: int,
        gcs_x: float, gcs_y: float, gcs_z: float, geom_error: wp.array(dtype=wp.uint8),
        launch_xy: wp.array3d(dtype=wp.float32), uav_initialization_id: int,
        battery_max: float, uav_alt: float, seed: int, u_prev_init: float,
    ):
        e = wp.tid()
        if done[e] == wp.uint8(0):
            return
        ep_step[e] = 0
        ep_id[e] = ep_id[e] + 1
        failed[e] = wp.uint8(0)
        terminated[e] = wp.uint8(0)
        truncated[e] = wp.uint8(0)
        reward[e] = 0.0
        intervention[e] = 0.0
        gcs_tp_drops[e] = 0
        for c in range(NUM_CELLS):
            valid = int(1)
            cx = (float(c % 20) + 0.5) * 50.0
            cy = (float(c // 20) + 0.5) * 50.0
            for k in range(n_b):
                bx = buildings[e * b_stride + k, 0]
                by = buildings[e * b_stride + k, 1]
                br = buildings[e * b_stride + k, 2]
                fourth=buildings[e*b_stride+k,3]
                if fourth < 0.0:
                    if _segment_hits_rect_xy_v234(cx,cy,cx,cy,bx,by,br,-fourth)!=0:
                        valid=0
                        break
                elif (cx - bx) * (cx - bx) + (cy - by) * (cy - by) <= br * br:
                    valid = 0
                    break
            if scene_v240 != 0:
                dx_g=cx-gcs_x
                dy_g=cy-gcs_y
                if dx_g*dx_g+dy_g*dy_g < target_exclusion_m*target_exclusion_m:
                    valid=0
            target_legal_mask[e, c] = wp.uint8(valid)
            truth[e, c] = wp.uint8(0)
            u_prev[e, c] = u_prev_init
            gcs_tp[e, c] = wp.uint8(0)
            gcs_tp_active[e, c] = wp.uint8(0)
            gcs_fp[e, c] = wp.uint8(0)
            gcs_fp_ever[e, c] = wp.uint8(0)
        for u in range(N_UAV):
            if uav_initialization_id == 1:
                pos[e, u, 0] = launch_xy[e, u, 0]
                pos[e, u, 1] = launch_xy[e, u, 1]
            else:
                pos[e, u, 0] = 90.0 + 120.0 * float(u)
                pos[e, u, 1] = 110.0 + 30.0 * float(u % 2)
            pos[e, u, 2] = uav_alt
            pos_xy[e, u, 0] = pos[e, u, 0]
            pos_xy[e, u, 1] = pos[e, u, 1]
            vel[e, u, 0] = 0.0
            vel[e, u, 1] = 0.0
            energy[e, u] = battery_max
            energy_comp[e, u] = 0.0
            unsafe_mask[e, u] = wp.uint8(0)
        pos[e, N_UAV, 0] = gcs_x
        pos[e, N_UAV, 1] = gcs_y
        pos[e, N_UAV, 2] = gcs_z
        count = int(0)
        if scene_v240 != 0:
            # V241: uniform reservoir sample WITHOUT replacement from the
            # world-specific legal target cells. No duplicate/invalid cell can
            # consume the budget, and no 300-draw rejection failure is possible.
            # Algorithm R: every legal cell has inclusion probability N/L.
            legal_seen = int(0)
            salt = _mission_seed_salt_v249(seed)
            for cid in range(NUM_CELLS):
                if target_legal_mask[e,cid] == wp.uint8(0):
                    continue
                if legal_seen < n_targets:
                    target_reservoir[e,legal_seen] = cid
                else:
                    rank = _target_rank_v249(salt, e, int(ep_id[e]), cid, legal_seen + 1)
                    if rank < n_targets:
                        target_reservoir[e,rank] = cid
                legal_seen += 1
            if legal_seen >= n_targets:
                for j in range(n_targets):
                    selected = target_reservoir[e,j]
                    truth[e,selected] = wp.uint8(1)
                    count += 1
        else:
            rng = wp.rand_init(_mix_seed_v103(seed ^ (wp.int32(wp.uint32(e)*wp.uint32(-1640531535))) ^ (ep_id[e] * 11939)))
            for _ in range(300):
                if count >= n_targets:
                    break
                cid = legal[wp.randi(rng, 0, legal_size)]
                if random_geometry != 0:
                    cx = (float(cid % 20) + 0.5) * 50.0
                    cy = (float(cid // 20) + 0.5) * 50.0
                    blocked = int(0)
                    for k in range(n_b):
                        bx = buildings[e * b_stride + k, 0]
                        by = buildings[e * b_stride + k, 1]
                        br = buildings[e * b_stride + k, 2]
                        fourth=buildings[e*b_stride+k,3]
                        if fourth<0.0:
                            if _segment_hits_rect_xy_v234(cx,cy,cx,cy,bx,by,br,-fourth)!=0:
                                blocked=1
                                break
                        elif (cx - bx) * (cx - bx) + (cy - by) * (cy - by) <= br * br:
                            blocked = 1
                            break
                    if blocked != 0:
                        continue
                if truth[e, cid] == wp.uint8(0):
                    truth[e, cid] = wp.uint8(1)
                    count += 1
        if count != n_targets or geom_error[e] != wp.uint8(0):
            failed[e] = wp.uint8(1)

    @wp.kernel
    def _finalize_reset_v79(
        net: NetworkBuffersV67, done: wp.array(dtype=wp.uint8),
    ):
        """Anchor mission_epoch_us after masked warmup and clear done flag on GPU."""
        e = wp.tid()
        if done[e] == wp.uint8(0):
            return
        net.mission_epoch_us[e] = net.now[e]
        # Warmup is not part of the mission's per-step energy ledger.
        # Keep MAC timers, carry state, and cumulative protocol counters intact.
        for r in range(N_UAV + 1):
            net.tx_airtime[e, r] = 0
            net.hello_extra_energy_j[e, r] = 0.0
            net.hello_tx_airtime_us[e, r] = 0
            net.data_extra_energy_j[e, r] = 0.0
            net.ack_extra_energy_j_v392[e, r] = 0.0
            net.data_tx_airtime_us[e, r] = 0
            net.rx_decoded_airtime_us[e, r] = 0
            net.tx_union_airtime_us_v388[e, r] = 0
            net.radio_listen_energy_j[e, r] = 0.0
        done[e] = wp.uint8(0)

    @wp.kernel
    def _observe_core_v79(
        net: NetworkBuffersV67, dims: SimDimsV67, pos: wp.array3d(dtype=wp.float32),
        vel: wp.array3d(dtype=wp.float32), batt: wp.array2d(dtype=wp.float32),
        blackout_xy: wp.array2d(dtype=wp.int32), n_bo: int, blackout_r: int, bo_stride: int, blackout_shape_id: int,
        obs: wp.array3d(dtype=wp.float32), mask: wp.array3d(dtype=wp.uint8),
        battery_max: float, qcap: float, v_max: float,
    ):
        e, u = wp.tid()
        x = pos[e, u, 0]
        y = pos[e, u, 1]
        gx = pos[e, N_UAV, 0]
        gy = pos[e, N_UAV, 1]
        dx = (gx - x) / 1000.0
        dy = (gy - y) / 1000.0
        soc = wp.clamp(batt[e, u] / battery_max, 0.0, 1.0)
        in_bo = _in_blackout_v67(x, y, GRID, 50.0, blackout_xy, n_bo, blackout_r, e * bo_stride, bo_stride, blackout_shape_id)
        own_radio = 1 if (net.radio_alive[e, u] != wp.uint8(0) and in_bo == 0 and soc > 0.0) else 0
        obs[e, u, 0] = x / 1000.0
        obs[e, u, 1] = y / 1000.0
        obs[e, u, 2] = vel[e, u, 0] / v_max
        obs[e, u, 3] = vel[e, u, 1] / v_max
        obs[e, u, 4] = soc
        obs[e, u, 5] = float(own_radio)
        obs[e, u, 6] = float(net.q_count[e, u]) / qcap
        obs[e, u, 7] = dx
        obs[e, u, 8] = dy
        obs[e, u, 9] = wp.sqrt(dx * dx + dy * dy)
        alive_u = net.radio_alive[e, u] != wp.uint8(0) and soc > 0.0
        valid_gcs = alive_u and net.route_hop[e, u, N_UAV] >= 0 and net.route_expiry[e, u, N_UAV] > net.now[e]
        obs[e, u, 10] = 1.0 if valid_gcs else 0.0
        # Receiver-local dirty_gcs fraction [0, 1], scaled by eligible origin-cell capacity
        dirty_cnt = int(0)
        for org in range(N_UAV):
            if org != u and dims.enable_data_mule == 0:
                continue
            base = org * NUM_CELLS
            for cid in range(NUM_CELLS):
                if int(net.ledger_gen[e, u, org, cid]) > int(net.ack_origin_gen[e, u, N_UAV, base + cid]):
                    dirty_cnt += 1
        dirty_capacity = N_UAV * NUM_CELLS if dims.enable_data_mule != 0 else NUM_CELLS
        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(dirty_capacity))
        # Normalize only across legal nonself destinations, matching NumPy.
        wm_cnt = int(0)
        if dims.enable_data_mule != 0:
            for dst in range(N_UAV + 1):
                if dst == u:
                    continue
                for idx in range(N_UAV * NUM_CELLS):
                    if int(net.ack_origin_gen[e, u, dst, idx]) >= 0:
                        wm_cnt += 1
            obs[e, u, 12] = float(wm_cnt) / float(N_UAV * N_UAV * NUM_CELLS)
        else:
            own_base = u * NUM_CELLS
            for dst in range(N_UAV + 1):
                if dst == u:
                    continue
                for cid in range(NUM_CELLS):
                    if int(net.ack_origin_gen[e, u, dst, own_base + cid]) >= 0:
                        wm_cnt += 1
            obs[e, u, 12] = float(wm_cnt) / float(N_UAV * NUM_CELLS)
        rcount = int(0)
        for peer in range(N_UAV + 1):
            if peer == u:
                continue
            if alive_u and net.route_hop[e, u, peer] >= 0 and net.route_expiry[e, u, peer] > net.now[e]:
                rcount += 1
        obs[e, u, 13] = float(rcount) / float(N_UAV)
        mask[e, u, 0] = wp.uint8(1)
        mask[e, u, 1] = wp.uint8(1) if (own_radio != 0 and valid_gcs and net.dirty_dest[e, u, N_UAV] != wp.uint8(0)) else wp.uint8(0)
        allowed = wp.uint8(0)
        # A valid GCS route does not make a peer transmission physically illegal.
        # Keep the selective GCS-first rule in the non-RL heuristic, not in the POMDP action mask.
        if own_radio != 0 and dims.enable_peer != 0:
            for peer in range(N_UAV):
                if peer == u:
                    continue
                hops = int(net.route_dist[e, u, peer])
                if (net.route_hop[e, u, peer] >= 0 and net.route_expiry[e, u, peer] > net.now[e]
                        and hops > 0 and hops <= dims.max_hops and net.dirty_dest[e, u, peer] != wp.uint8(0)):
                    allowed = wp.uint8(1)
        mask[e, u, 2] = allowed

    @wp.kernel
    def _observe_core_v79_unfailed(
        net: NetworkBuffersV67, dims: SimDimsV67, pos: wp.array3d(dtype=wp.float32),
        vel: wp.array3d(dtype=wp.float32), batt: wp.array2d(dtype=wp.float32),
        blackout_xy: wp.array2d(dtype=wp.int32), n_bo: int, blackout_r: int, bo_stride: int, blackout_shape_id: int,
        obs: wp.array3d(dtype=wp.float32), mask: wp.array3d(dtype=wp.uint8),
        battery_max: float, qcap: float, v_max: float,
        blocked: wp.array(dtype=wp.uint8),
    ):
        e, u = wp.tid()
        if blocked[e] != wp.uint8(0):
            return
        x = pos[e, u, 0]
        y = pos[e, u, 1]
        gx = pos[e, N_UAV, 0]
        gy = pos[e, N_UAV, 1]
        dx = (gx - x) / 1000.0
        dy = (gy - y) / 1000.0
        soc = wp.clamp(batt[e, u] / battery_max, 0.0, 1.0)
        in_bo = _in_blackout_v67(x, y, GRID, 50.0, blackout_xy, n_bo, blackout_r, e * bo_stride, bo_stride, blackout_shape_id)
        own_radio = 1 if (net.radio_alive[e, u] != wp.uint8(0) and in_bo == 0 and soc > 0.0) else 0
        obs[e, u, 0] = x / 1000.0
        obs[e, u, 1] = y / 1000.0
        obs[e, u, 2] = vel[e, u, 0] / v_max
        obs[e, u, 3] = vel[e, u, 1] / v_max
        obs[e, u, 4] = soc
        obs[e, u, 5] = float(own_radio)
        obs[e, u, 6] = float(net.q_count[e, u]) / qcap
        obs[e, u, 7] = dx
        obs[e, u, 8] = dy
        obs[e, u, 9] = wp.sqrt(dx * dx + dy * dy)
        alive_u = net.radio_alive[e, u] != wp.uint8(0) and soc > 0.0
        valid_gcs = alive_u and net.route_hop[e, u, N_UAV] >= 0 and net.route_expiry[e, u, N_UAV] > net.now[e]
        obs[e, u, 10] = 1.0 if valid_gcs else 0.0
        # Receiver-local dirty_gcs fraction [0, 1], scaled by eligible origin-cell capacity
        dirty_cnt = int(0)
        for org in range(N_UAV):
            if org != u and dims.enable_data_mule == 0:
                continue
            base = org * NUM_CELLS
            for cid in range(NUM_CELLS):
                if int(net.ledger_gen[e, u, org, cid]) > int(net.ack_origin_gen[e, u, N_UAV, base + cid]):
                    dirty_cnt += 1
        dirty_capacity = N_UAV * NUM_CELLS if dims.enable_data_mule != 0 else NUM_CELLS
        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(dirty_capacity))
        # Normalize only across legal nonself destinations, matching NumPy.
        wm_cnt = int(0)
        if dims.enable_data_mule != 0:
            for dst in range(N_UAV + 1):
                if dst == u:
                    continue
                for idx in range(N_UAV * NUM_CELLS):
                    if int(net.ack_origin_gen[e, u, dst, idx]) >= 0:
                        wm_cnt += 1
            obs[e, u, 12] = float(wm_cnt) / float(N_UAV * N_UAV * NUM_CELLS)
        else:
            own_base = u * NUM_CELLS
            for dst in range(N_UAV + 1):
                if dst == u:
                    continue
                for cid in range(NUM_CELLS):
                    if int(net.ack_origin_gen[e, u, dst, own_base + cid]) >= 0:
                        wm_cnt += 1
            obs[e, u, 12] = float(wm_cnt) / float(N_UAV * NUM_CELLS)
        rcount = int(0)
        for peer in range(N_UAV + 1):
            if peer == u:
                continue
            if alive_u and net.route_hop[e, u, peer] >= 0 and net.route_expiry[e, u, peer] > net.now[e]:
                rcount += 1
        obs[e, u, 13] = float(rcount) / float(N_UAV)
        mask[e, u, 0] = wp.uint8(1)
        mask[e, u, 1] = wp.uint8(1) if (own_radio != 0 and valid_gcs and net.dirty_dest[e, u, N_UAV] != wp.uint8(0)) else wp.uint8(0)
        allowed = wp.uint8(0)
        # A valid GCS route does not make a peer transmission physically illegal.
        # Keep the selective GCS-first rule in the non-RL heuristic, not in the POMDP action mask.
        if own_radio != 0 and dims.enable_peer != 0:
            for peer in range(N_UAV):
                if peer == u:
                    continue
                hops = int(net.route_dist[e, u, peer])
                if (net.route_hop[e, u, peer] >= 0 and net.route_expiry[e, u, peer] > net.now[e]
                        and hops > 0 and hops <= dims.max_hops and net.dirty_dest[e, u, peer] != wp.uint8(0)):
                    allowed = wp.uint8(1)
        mask[e, u, 2] = allowed

    @wp.kernel
    def _observe_map_v79(  # S06: semantic pooling (max m_T, min m_F, mean m_U) is a non-simplex actor feature
        net: NetworkBuffersV67, pos: wp.array3d(dtype=wp.float32),
        ep_step: wp.array(dtype=wp.int32), obs: wp.array3d(dtype=wp.float32),
        logmf: wp.float64, logme: wp.float64, eta: float, ref_age: float,
        static_raw_count: int, zhang_max: int,
    ):
        e, u, bid = wp.tid()
        cy = bid // 10
        cx = bid % 10
        t_max = float(0.0)
        f_min = float(1.0)
        u_avg = float(0.0)
        age_max = float(0.0)
        now = int(ep_step[e])
        for yy in range(2):
            for xx in range(2):
                cid = (2 * cy + yy) * 20 + 2 * cx + xx
                ds = _fuse_uq88_v364(net, e, u, cid, now, logmf, logme, eta, static_raw_count, zhang_max)
                t_max = wp.max(t_max, ds[0])
                f_min = wp.min(f_min, ds[1])
                u_avg += 0.25 * ds[2]
                latest = int(-1)
                for org in range(N_UAV):
                    if int(net.ledger_pos[e, u, org, cid]) + int(net.ledger_neg[e, u, org, cid]) > 0:
                        latest = wp.max(latest, int(net.ledger_gen[e, u, org, cid]))
                age = 1.0 if latest < 0 else wp.clamp(float(now - latest) / ref_age, 0.0, 1.0)
                age_max = wp.max(age_max, age)
        obs[e, u, 14 + bid] = t_max
        obs[e, u, 114 + bid] = f_min
        obs[e, u, 214 + bid] = u_avg
        obs[e, u, 314 + bid] = age_max
        ux=pos[e,u,0]
        uy=pos[e,u,1]
        if ux>=0.0 and ux<=1000.0 and uy>=0.0 and uy<=1000.0:
            px=wp.clamp(int(wp.floor(ux/50.0)),0,19)//2
            py=wp.clamp(int(wp.floor(uy/50.0)),0,19)//2
            obs[e,u,414+bid]=1.0 if px==cx and py==cy else 0.0
        else:
            obs[e,u,414+bid]=0.0

    @wp.kernel
    def _observe_map_v79_unfailed(  # S06: semantic pooling (max m_T, min m_F, mean m_U) is a non-simplex actor feature
        net: NetworkBuffersV67, pos: wp.array3d(dtype=wp.float32),
        ep_step: wp.array(dtype=wp.int32), obs: wp.array3d(dtype=wp.float32),
        logmf: wp.float64, logme: wp.float64, eta: float, ref_age: float,
        static_raw_count: int, zhang_max: int,
        blocked: wp.array(dtype=wp.uint8),
    ):
        e, u, bid = wp.tid()
        if blocked[e] != wp.uint8(0):
            return
        cy = bid // 10
        cx = bid % 10
        t_max = float(0.0)
        f_min = float(1.0)
        u_avg = float(0.0)
        age_max = float(0.0)
        now = int(ep_step[e])
        for yy in range(2):
            for xx in range(2):
                cid = (2 * cy + yy) * 20 + 2 * cx + xx
                ds = _fuse_uq88_v364(net, e, u, cid, now, logmf, logme, eta, static_raw_count, zhang_max)
                t_max = wp.max(t_max, ds[0])
                f_min = wp.min(f_min, ds[1])
                u_avg += 0.25 * ds[2]
                latest = int(-1)
                for org in range(N_UAV):
                    if int(net.ledger_pos[e, u, org, cid]) + int(net.ledger_neg[e, u, org, cid]) > 0:
                        latest = wp.max(latest, int(net.ledger_gen[e, u, org, cid]))
                age = 1.0 if latest < 0 else wp.clamp(float(now - latest) / ref_age, 0.0, 1.0)
                age_max = wp.max(age_max, age)
        obs[e, u, 14 + bid] = t_max
        obs[e, u, 114 + bid] = f_min
        obs[e, u, 214 + bid] = u_avg
        obs[e, u, 314 + bid] = age_max
        ux=pos[e,u,0]
        uy=pos[e,u,1]
        if ux>=0.0 and ux<=1000.0 and uy>=0.0 and uy<=1000.0:
            px=wp.clamp(int(wp.floor(ux/50.0)),0,19)//2
            py=wp.clamp(int(wp.floor(uy/50.0)),0,19)//2
            obs[e,u,414+bid]=1.0 if px==cx and py==cy else 0.0
        else:
            obs[e,u,414+bid]=0.0

    @wp.kernel
    def _clear_masked_diagnostics_v79(
        mask: wp.array(dtype=wp.uint8),
        terminal_reason: wp.array(dtype=wp.uint8),
        safety_reason: wp.array(dtype=wp.uint8),
        reward_components: wp.array2d(dtype=wp.float32),
    ):
        """Reset selected-world diagnostics and reward decomposition atomically."""
        e=wp.tid()
        if mask[e] != wp.uint8(0):
            terminal_reason[e]=wp.uint8(0)
            safety_reason[e]=wp.uint8(0)
            for k in range(8):
                reward_components[e, k] = 0.0
