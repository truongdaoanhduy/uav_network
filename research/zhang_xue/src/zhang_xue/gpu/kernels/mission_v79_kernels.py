"""V79 Warp GPU physics, 3D-occluded sensing, DS-AoI fusion, and reward kernels."""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, wp
from zhang_xue.gpu.kernels.rect_geometry_v234 import _segment_hits_rect_xy_v234, _segment_hits_rect3d_height_v251, _rectangle_height_v251, _rect_nearest_xy_v234, _segment_hits_rounded_rect_xy_v394

N_UAV = 6
GRID = 20
NUM_CELLS = 400
if HAS_WARP:
    from .battery_debit_v388 import debit_battery_v388
    from .segment_geometry_v388 import _segment_dist2_v79, _segment_hits_cylinder_3d_v79
    from .mission_rng_v249 import _mission_seed_salt_v249, _sensor_uniform_v249
    from .mission_v79_ds import _deng_norm_v79, _ds_v79, _neg_expm1_v79
    from .mission_v79_fusion_v395 import _fuse_uq88_v364
    from .mission_v79_motion_v414 import (_mix_seed_v103, _safe_xy_v79, _pair_safe_v79, _move_v79)
    @wp.func
    def _sense_visible_lane_v249(
        e: int, u: int, counter_rng: int,
        net: NetworkBuffersV67, pos: wp.array3d(dtype=wp.float32),
        truth: wp.array2d(dtype=wp.uint8), ep_step: wp.array(dtype=wp.int32),
        ep_id: wp.array(dtype=wp.int32), battery: wp.array2d(dtype=wp.float32),
        unsafe_mask: wp.array2d(dtype=wp.uint8), failed: wp.array(dtype=wp.uint8),
        b: wp.array2d(dtype=wp.float32), n_b: int, b_stride: int, seed: int, pd: float, pf: float, eta: float,
        static_raw_count: int, cooldown_steps: int, fov_radius_m: float,
    ):
        if (failed[e] != wp.uint8(0) or battery[e, u] <= 0.0
                or unsafe_mask[e, u] != wp.uint8(0) or net.overflow[e] != wp.uint8(0)):
            return
        x = pos[e, u, 0]
        y = pos[e, u, 1]
        # A drone already outside the modeled AoI must not observe border
        # cells from across the invisible outer boundary in no-shield mode.
        if x < 0.0 or x > 1000.0 or y < 0.0 or y > 1000.0:
            return
        z = pos[e, u, 2]
        cx = wp.clamp(int(wp.floor(x / 50.0)), 0, GRID - 1)
        cy = wp.clamp(int(wp.floor(y / 50.0)), 0, GRID - 1)
        t = int(ep_step[e]) + 1
        rng = wp.uint32(0)
        salt = wp.uint64(0)
        if counter_rng != 0:
            salt = _mission_seed_salt_v249(seed)
        else:
            rng = wp.uint32(seed) ^ (wp.uint32(e) * wp.uint32(-1640531535)) ^ (wp.uint32(ep_id[e]) * wp.uint32(11939)) ^ (wp.uint32(u) * wp.uint32(131)) ^ (wp.uint32(t) * wp.uint32(1013))
        span = int(wp.ceil(fov_radius_m / 50.0))
        for i in range(2 * span + 1):
            for j in range(2 * span + 1):
                ix = cx + i - span
                iy = cy + j - span
                if ix < 0 or iy < 0 or ix >= GRID or iy >= GRID:
                    continue
                cell_x = (float(ix) + 0.5) * 50.0
                cell_y = (float(iy) + 0.5) * 50.0
                ddx = cell_x - x
                ddy = cell_y - y
                if ddx * ddx + ddy * ddy > fov_radius_m * fov_radius_m:
                    continue
                blocked = int(0)
                for k in range(n_b):
                    bx = b[e * b_stride + k, 0]
                    by = b[e * b_stride + k, 1]
                    br = b[e * b_stride + k, 2]
                    bh = b[e * b_stride + k, 3]
                    if bh < 0.0:
                        if _segment_hits_rect_xy_v234(cell_x,cell_y,cell_x,cell_y,bx,by,br,-bh)!=0:
                            blocked=1
                            break
                        if _segment_hits_rect3d_height_v251(x,y,z,cell_x,cell_y,0.0,bx,by,br,-bh,_rectangle_height_v251(b,e*b_stride+k))!=0:
                            blocked=1
                            break
                    else:
                        if (cell_x - bx) * (cell_x - bx) + (cell_y - by) * (cell_y - by) <= br * br:
                            blocked = 1
                            break
                        if _segment_hits_cylinder_3d_v79(x, y, z, cell_x, cell_y, 0.0, bx, by, br, bh) != 0:
                            blocked = 1
                            break
                if blocked != 0:
                    continue
                cid = iy * GRID + ix
                # Reuse provenance-local last ACCEPTED observation tick. A
                # suppressed revisit changes neither DS counts nor timestamps.
                if cooldown_steps > 0:
                    last_accept = int(net.ledger_gen[e, u, u, cid])
                    if last_accept >= 0 and t - last_accept < cooldown_steps:
                        continue
                q = wp.float32(pd) if truth[e, cid] != wp.uint8(0) else wp.float32(pf)
                # Same visible cell, tick, origin and map seed use the same draw across policies.
                # Occlusion and cooldown decisions for other cells cannot shift this stream.
                draw = _sensor_uniform_v249(salt, e, int(ep_id[e]), u, t, cid) if counter_rng != 0 else wp.randf(wp.rand_init(_mix_seed_v103(int(rng ^ (wp.uint32(cid)*wp.uint32(-2048144777))))))
                detected = draw < q
                if static_raw_count != 0:
                    np_v = int(net.ledger_pos[e, u, u, cid])
                    nn_v = int(net.ledger_neg[e, u, u, cid])
                    if detected:
                        np_v = wp.min(65535, np_v + 1)
                    else:
                        nn_v = wp.min(65535, nn_v + 1)
                    net.ledger_pos[e, u, u, cid] = wp.uint16(np_v)
                    net.ledger_neg[e, u, u, cid] = wp.uint16(nn_v)
                    net.ledger_gen[e, u, u, cid] = wp.int16(t)
                    net.ledger_rx_age_s[e,u,u,cid]=wp.float32(0.0)
                    continue
                old_t = int(net.ledger_gen[e, u, u, cid])
                p = float(net.ledger_pos[e, u, u, cid]) / 256.0
                n = float(net.ledger_neg[e, u, u, cid]) / 256.0
                if old_t >= 0 and t > old_t:
                    decay = wp.exp(-eta * float(t - old_t))
                    p = p * decay
                    n = n * decay
                if detected:
                    p = p + 1.0
                else:
                    n = n + 1.0
                net.ledger_pos[e, u, u, cid] = wp.uint16(wp.clamp(int(wp.round(p * 256.0)), 0, 65535))
                net.ledger_neg[e, u, u, cid] = wp.uint16(wp.clamp(int(wp.round(n * 256.0)), 0, 65535))
                net.ledger_gen[e, u, u, cid] = wp.int16(t)
    @wp.kernel
    def _sense_visible_v79(
        net: NetworkBuffersV67, pos: wp.array3d(dtype=wp.float32),
        truth: wp.array2d(dtype=wp.uint8), ep_step: wp.array(dtype=wp.int32),
        ep_id: wp.array(dtype=wp.int32), battery: wp.array2d(dtype=wp.float32),
        unsafe_mask: wp.array2d(dtype=wp.uint8), failed: wp.array(dtype=wp.uint8),
        b: wp.array2d(dtype=wp.float32), n_b: int, b_stride: int, seed: int, pd: float, pf: float, eta: float,
        static_raw_count: int, cooldown_steps: int,
    ):
        e, u = wp.tid()
        _sense_visible_lane_v249(
            e, u, 0, net, pos, truth, ep_step, ep_id, battery, unsafe_mask, failed,
            b, n_b, b_stride, seed, pd, pf, eta, static_raw_count, cooldown_steps, 50.0,
        )
    @wp.kernel
    def _sense_visible_v249(
        net: NetworkBuffersV67, pos: wp.array3d(dtype=wp.float32),
        truth: wp.array2d(dtype=wp.uint8), ep_step: wp.array(dtype=wp.int32),
        ep_id: wp.array(dtype=wp.int32), battery: wp.array2d(dtype=wp.float32),
        unsafe_mask: wp.array2d(dtype=wp.uint8), failed: wp.array(dtype=wp.uint8),
        b: wp.array2d(dtype=wp.float32), n_b: int, b_stride: int, seed: int, pd: float, pf: float, eta: float,
        static_raw_count: int, cooldown_steps: int,
    ):
        e, u = wp.tid()
        _sense_visible_lane_v249(
            e, u, 1, net, pos, truth, ep_step, ep_id, battery, unsafe_mask, failed,
            b, n_b, b_stride, seed, pd, pf, eta, static_raw_count, cooldown_steps, 50.0,
        )
    @wp.func
    def _fuse_uq88_v79(
        net: NetworkBuffersV67, e: int, receiver: int, cid: int, t: int,
        logmf: wp.float64, logme: wp.float64, eta: float, static_raw_count: int,
    ) -> wp.vec3:
        # Backward-compatible direct callers (V89 source tests/legacy monitor)
        # remain SUM; V364 main world uses the explicit mode-aware function.
        return _fuse_uq88_v364(net,e,receiver,cid,t,logmf,logme,eta,static_raw_count,0)
    @wp.kernel
    def _reward_v79(
        net: NetworkBuffersV67, truth: wp.array2d(dtype=wp.uint8),
        prev_u: wp.array2d(dtype=wp.float32), tp: wp.array2d(dtype=wp.uint8),
        tp_active: wp.array2d(dtype=wp.uint8), tp_drops: wp.array(dtype=wp.int32),
        fp: wp.array2d(dtype=wp.uint8), fp_ever: wp.array2d(dtype=wp.uint8),
        battery: wp.array2d(dtype=wp.float32), ep_step: wp.array(dtype=wp.int32),
        failed: wp.array(dtype=wp.uint8), safety_reason: wp.array(dtype=wp.uint8),
        intervention: wp.array(dtype=wp.float32),
        reward: wp.array(dtype=wp.float32), components: wp.array2d(dtype=wp.float32),
        terminated: wp.array(dtype=wp.uint8),
        truncated: wp.array(dtype=wp.uint8), done: wp.array(dtype=wp.uint8),
        terminal_reason: wp.array(dtype=wp.uint8),
        logmf: wp.float64, logme: wp.float64, eta: float, static_raw_count: int,
        confirm: float, uncert_ceiling: float,
        r_tp: float, r_fp: float, fp_hold: float, unlatch_flags: int,
        safety_pen: float, w_aoi: float, w_loc: float, w_block: float,
        lambda_b: float, aoi_penalty: float, ref_age: float, horizon: int,
        shared_coverage_reward: int, explore_mode: int, num_targets: int,
        zhang_max: int,
    ):
        e = wp.tid()
        if done[e] != wp.uint8(0):
            reward[e]=0.0
            for i in range(8):
                components[e,i]=0.0
            return
        if (safety_reason[e] & wp.uint8(144)) != wp.uint8(0):
            return
        t = int(ep_step[e]) + 1
        loc = float(0.0)
        delivered = float(0.0)
        fp_pen = float(0.0)
        fp_active = int(0)
        aoi = float(0.0)
        confirmed = int(0)
        for cid in range(NUM_CELLS):
            if w_loc>0.0:
                p = float(0.0)
                n = float(0.0)
                for u in range(N_UAV):
                    if net.ledger_gen[e, u, u, cid] < 0:
                        continue
                    age = wp.max(0.0, float(t - int(net.ledger_gen[e, u, u, cid])))
                    discount = 1.0 if static_raw_count != 0 else wp.exp(-eta * age) * (1.0 / 256.0)
                    plus = float(net.ledger_pos[e, u, u, cid]) * discount
                    minus = float(net.ledger_neg[e, u, u, cid]) * discount
                    if zhang_max != 0:
                        p = wp.max(p, plus)
                        n = wp.max(n, minus)
                    else:
                        p += plus
                        n += minus
                if p + n > 0.0:
                    if explore_mode == 2:
                        u_cov = float(0.0)
                    elif shared_coverage_reward != 0:
                        u_cov = wp.pow(0.5, p + n)
                    else:
                        ds = _ds_v79(p, n, logmf, logme)
                        u_cov = _deng_norm_v79(ds[0], ds[1], ds[2]) if explore_mode == 1 else ds[2]
                    if u_cov < prev_u[e, cid]:
                        loc += w_loc * (prev_u[e, cid] - u_cov)
                        prev_u[e, cid] = u_cov
            m = _fuse_uq88_v364(net, e, N_UAV, cid, t, logmf, logme, eta, static_raw_count, zhang_max)
            # Zhang Eq.(18),(28): when ceiling=1 the decision is ONLY m(F)>=tau.
            # Earlier variants keep the optional m(U)<=ceiling criterion.
            target_qualifies = m[0] >= confirm
            if uncert_ceiling < 1.0:
                target_qualifies = target_qualifies and m[2] <= uncert_ceiling
            if target_qualifies:
                if truth[e, cid] != wp.uint8(0):
                    tp_active[e, cid] = wp.uint8(1)
                    if tp[e, cid] == wp.uint8(0):
                        tp[e, cid] = wp.uint8(1)
                        trigger_rx=net.gcs_trigger_rx_us[e,cid]
                        trigger_gen=int(net.gcs_trigger_gen[e,cid])
                        rx_t=float(trigger_rx-net.mission_epoch_us[e])/1.0e6 if trigger_rx>=0 else float(t)
                        gen_t=float(trigger_gen) if trigger_gen>=0 else float(net.gcs_latest[e,cid])
                        delay = wp.max(0.0, rx_t - gen_t)
                        delivered += r_tp + w_aoi * wp.exp(-delay / ref_age)
                elif truth[e, cid] == wp.uint8(0) and fp[e, cid] == wp.uint8(0):
                    fp[e, cid] = wp.uint8(1)
                    if fp_ever[e, cid] == wp.uint8(0):
                        fp_ever[e, cid] = wp.uint8(1)
                        fp_pen += r_fp
            else:
                # Bit 0 preserves original FP unlatch; bit 1 is explicit V401
                # TP LIVE belief unlatch. Ever-confirmed tp[] never clears.
                if (unlatch_flags & 2)!=0 and truth[e,cid]!=wp.uint8(0) and tp_active[e,cid]!=wp.uint8(0):
                    tp_active[e,cid]=wp.uint8(0)
                    tp_drops[e]=tp_drops[e]+1
                if (unlatch_flags & 1)!=0 and truth[e,cid]==wp.uint8(0) and fp[e,cid]!=wp.uint8(0):
                    fp[e,cid]=wp.uint8(0)
            if fp[e, cid] != wp.uint8(0):
                fp_active += 1
            if truth[e, cid] != wp.uint8(0) and tp_active[e, cid] != wp.uint8(0):
                confirmed += 1
            last = int(net.gcs_latest[e, cid])
            aoi += wp.max(0.0, float(t - last)) if last >= 0 else float(t)
        energy_alive = int(0)
        air = float(0.0)
        for u in range(N_UAV):
            if battery[e, u] > 0.0:
                energy_alive += 1
            air += float(net.tx_airtime[e, u]) / 1.0e6
        safety_failed = failed[e] != wp.uint8(0)
        mission_success = confirmed >= num_targets and not safety_failed
        fail_pen = safety_pen if safety_failed else 0.0
        components[e, 0] = loc
        components[e, 1] = delivered
        components[e, 2] = -fp_pen
        components[e, 3] = -fp_hold * float(fp_active)
        components[e, 4] = -fail_pen
        components[e, 5] = -w_block * intervention[e]
        components[e, 6] = -lambda_b * air
        components[e, 7] = -aoi_penalty * aoi / (float(NUM_CELLS) * ref_age)
        reward[e] = (
            loc + delivered - fp_pen - fp_hold * float(fp_active) - fail_pen
            - w_block * intervention[e] - lambda_b * air
            - aoi_penalty * aoi / (float(NUM_CELLS) * ref_age)
        )
        if safety_failed:  # Keep DS evidence, but pay only the failure penalty.
            for i in range(8):
                components[e, i] = 0.0
            components[e, 4] = -fail_pen
            reward[e] = -fail_pen
        ep_step[e] = t
        is_term = wp.uint8(1) if (mission_success or energy_alive == 0 or safety_failed) else wp.uint8(0)
        is_trunc = wp.uint8(1) if (is_term == wp.uint8(0) and t >= horizon) else wp.uint8(0)
        terminated[e] = is_term
        truncated[e] = is_trunc
        done[e] = wp.uint8(1) if (is_term != wp.uint8(0) or is_trunc != wp.uint8(0)) else wp.uint8(0)
        # Bitmask: 1=unsafe; 2=all batteries empty; 4=safe DS completion; 8=time limit.
        reason = 0
        if safety_failed:
            reason = reason + 1
        if energy_alive == 0:
            reason = reason + 2
        if mission_success:
            reason = reason + 4
        if is_trunc != wp.uint8(0):
            reason = reason + 8
        terminal_reason[e] = wp.uint8(reason)
