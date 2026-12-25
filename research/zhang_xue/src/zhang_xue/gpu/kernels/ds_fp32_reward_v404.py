"""Symmetric FP32 V79 + Zhang reward, original historical FP64 remains."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp,NetworkBuffersV67,SimDimsV67
from zhang_xue.gpu.kernels.mission_v79_kernels import NUM_CELLS,N_UAV
if HAS_WARP:
    from .ds_fp32_core_v404 import _ds_sym_fp32_v404,_fuse_uq88_fp32_v404
    from .mission_v79_ds import _deng_norm_v79

    @wp.kernel
    def _compute_zhang_reward_fp32_v404(net:NetworkBuffersV67,
            truth:wp.array2d(dtype=wp.uint8),ever_tp:wp.array2d(dtype=wp.uint8),
            step:wp.array(dtype=wp.int32),
            prev_u:wp.array2d(dtype=wp.float32),above:wp.array2d(dtype=wp.uint8),
            deltas:wp.array2d(dtype=wp.float32),crossings:wp.array2d(dtype=wp.uint8),
            blocked:wp.array(dtype=wp.uint8),failed:wp.array(dtype=wp.uint8),
            logm:float,eta:float,threshold:float,
            uncertainty_ceiling:float,zhang_max:int,static_raw_count:int,once_per_cell:int,
            require_truth:int,enforce_c3:int,split_c3_reward:int,c3_gates_cognition:int,
            cache:wp.array3d(dtype=wp.float32),use_cache:int):
        e,c=wp.tid()
        deltas[e,c]=0.0
        crossings[e,c]=wp.uint8(0)
        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
            return
        t=int(step[e])
        # Zhang local team cognition is independent of GCS delivery latency.
        # A blackout may delay verification, but local sensing still reduces U.
        need_local=(enforce_c3==0 or (split_c3_reward!=0 and c3_gates_cognition==0))
        ds_local=wp.vec3(0.0,0.0,1.0)
        if need_local:
            p=float(0.0)
            n=float(0.0)
            for u in range(N_UAV):
                if net.ledger_gen[e,u,u,c]<0:
                    continue
                if static_raw_count!=0:
                    plus=float(net.ledger_pos[e,u,u,c])
                    minus=float(net.ledger_neg[e,u,u,c])
                else:
                    age=wp.max(0.0,float(t-int(net.ledger_gen[e,u,u,c])))
                    weight=wp.exp(-eta*age)*(1.0/256.0)
                    plus=float(net.ledger_pos[e,u,u,c])*weight
                    minus=float(net.ledger_neg[e,u,u,c])*weight
                if zhang_max!=0:
                    p=wp.max(p,plus)
                    n=wp.max(n,minus)
                else:
                    p+=plus
                    n+=minus
            ds_local=_ds_sym_fp32_v404(p,n,logm)
        ds_verify=ds_local
        if enforce_c3!=0:
            if use_cache!=0:
                ds_verify=wp.vec3(cache[e,c,0],cache[e,c,1],cache[e,c,2])
            else:
                ds_verify=_fuse_uq88_fp32_v404(net,e,6,c,t,logm,eta,static_raw_count,zhang_max)
        ds_cognitive=ds_local
        if enforce_c3!=0 and (split_c3_reward==0 or c3_gates_cognition!=0):
            ds_cognitive=ds_verify
        # Xue Eq.(12) marks a confirmed target completed for the search
        # objective. The GCS may still receive its newer observations, but
        # strict-C3 cannot farm repeated r1 as certainty approaches 1.
        # The FIRST crossing still pays full Zhang r1+r2 (above==0).
        completed=(c3_gates_cognition!=0 and
                   ever_tp[e,c]!=wp.uint8(0) and above[e,c]!=wp.uint8(0))
        deltas[e,c]=0.0 if completed else prev_u[e,c]-ds_cognitive[2]
        if not completed:
            prev_u[e,c]=ds_cognitive[2]
        eligible=(truth[e,c]!=wp.uint8(0)) if require_truth!=0 else True
        found=eligible and ds_verify[0]>=threshold
        if uncertainty_ceiling<1.0:
            found=found and ds_verify[2]<=uncertainty_ceiling
        if found and above[e,c]==wp.uint8(0):
            crossings[e,c]=wp.uint8(1)
        if once_per_cell!=0:
            if found:above[e,c]=wp.uint8(1)
        else:
            above[e,c]=wp.uint8(1) if found else wp.uint8(0)

    @wp.kernel
    def _reward_fp32_v404(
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
        logm:float, eta: float, static_raw_count: int,
        confirm: float, uncert_ceiling: float,
        r_tp: float, r_fp: float, fp_hold: float, unlatch_flags: int,
        safety_pen: float, w_aoi: float, w_loc: float, w_block: float,
        lambda_b: float, aoi_penalty: float, ref_age: float, horizon: int,
        shared_coverage_reward: int, explore_mode: int, num_targets: int,
        zhang_max: int, cache:wp.array3d(dtype=wp.float32), use_cache:int,
    ):
        e = wp.tid()
        if done[e] != wp.uint8(0):
            reward[e]=0.0
            for i in range(8):
                components[e,i]=0.0
            return
        # Rejected ticks do not commit reward state or logical time. The
        # shared dispatcher publishes their terminal penalty afterwards.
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
                        ds = _ds_sym_fp32_v404(p, n, logm)
                        u_cov = _deng_norm_v79(ds[0], ds[1], ds[2]) if explore_mode == 1 else ds[2]
                    if u_cov < prev_u[e, cid]:
                        loc += w_loc * (prev_u[e, cid] - u_cov)
                        prev_u[e, cid] = u_cov
            if use_cache!=0:
                m=wp.vec3(cache[e,cid,0],cache[e,cid,1],cache[e,cid,2])
            else:
                m = _fuse_uq88_fp32_v404(net, e, N_UAV, cid, t, logm, eta, static_raw_count, zhang_max)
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
                        rx_t=float(trigger_rx-net.mission_epoch_us[e])/1.0e6 if trigger_rx>=net.mission_epoch_us[e] else float(t)
                        last_t=int(net.gcs_latest[e,cid])
                        gen_t=float(trigger_gen) if trigger_gen>=0 else (float(last_t) if last_t>=0 else rx_t)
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
