"""Symmetric FP32 observation and GCS gain Warp kernels."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp,NetworkBuffersV67,SimDimsV67
if HAS_WARP:
    from .mission_v79_kernels import N_UAV
    from .ds_fp32_core_v404 import _fuse_uq88_fp32_v404

    @wp.kernel
    def _native_cell_local_fu_fp32_v404(
        net: NetworkBuffersV67,
        pos: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        ep_step: wp.array(dtype=wp.int32),
        out: wp.array3d(dtype=wp.float32),
        logm:float, eta: float, static_raw_count: int,
        outside_is_unknown: int, zhang_max: int,
    ):
        e, u = wp.tid()
        if battery[e,u]<=0.0:
            out[e,u,0]=0.0
            out[e,u,1]=1.0
            return
        # Under V284 no-shield, UAVs can leave 1km^2. Do not alias an
        # out-of-domain location to a border DS cell that was never observed.
        if outside_is_unknown != 0 and (
            pos[e,u,0] < 0.0 or pos[e,u,0] > 1000.0
            or pos[e,u,1] < 0.0 or pos[e,u,1] > 1000.0
        ):
            out[e,u,0]=0.0
            out[e,u,1]=1.0
            return
        # Exactly same cell convention as V79/V278 (50m cells, bounds [0,19]).
        cx = int(wp.clamp(wp.floor(pos[e, u, 0] / 50.0), 0.0, 19.0))
        cy = int(wp.clamp(wp.floor(pos[e, u, 1] / 50.0), 0.0, 19.0))
        cid = cy * 20 + cx
        mass = _fuse_uq88_fp32_v404(
            net, e, u, cid, int(ep_step[e]),
            logm, eta, static_raw_count, zhang_max,
        )
        out[e, u, 0] = mass[0]  # F: target-present mass
        out[e, u, 1] = mass[2]  # U: unresolved mass
    @wp.kernel
    def _native_cell_local_fu_fp32_masked_v409(
        net: NetworkBuffersV67,
        pos: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        ep_step: wp.array(dtype=wp.int32),
        out: wp.array3d(dtype=wp.float32),
        logm:float, eta: float, static_raw_count: int,
        outside_is_unknown: int, zhang_max: int,
        only_mask: wp.array(dtype=wp.uint8),
    ):
        e, u = wp.tid()
        if only_mask[e]==wp.uint8(0):return
        if battery[e,u]<=0.0:
            out[e,u,0]=0.0
            out[e,u,1]=1.0
            return
        # Under V284 no-shield, UAVs can leave 1km^2. Do not alias an
        # out-of-domain location to a border DS cell that was never observed.
        if outside_is_unknown != 0 and (
            pos[e,u,0] < 0.0 or pos[e,u,0] > 1000.0
            or pos[e,u,1] < 0.0 or pos[e,u,1] > 1000.0
        ):
            out[e,u,0]=0.0
            out[e,u,1]=1.0
            return
        # Exactly same cell convention as V79/V278 (50m cells, bounds [0,19]).
        cx = int(wp.clamp(wp.floor(pos[e, u, 0] / 50.0), 0.0, 19.0))
        cy = int(wp.clamp(wp.floor(pos[e, u, 1] / 50.0), 0.0, 19.0))
        cid = cy * 20 + cx
        mass = _fuse_uq88_fp32_v404(
            net, e, u, cid, int(ep_step[e]),
            logm, eta, static_raw_count, zhang_max,
        )
        out[e, u, 0] = mass[0]  # F: target-present mass
        out[e, u, 1] = mass[2]  # U: unresolved mass
    @wp.kernel
    def update_gcs_info_fp32_v404(s:NetworkBuffersV67,d:SimDimsV67,
            ep:wp.array(dtype=wp.int32),step:wp.array(dtype=wp.int32),
            last_ep:wp.array(dtype=wp.int32),last_step:wp.array(dtype=wp.int32),
            minimum:wp.array2d(dtype=wp.float32),delta:wp.array2d(dtype=wp.float32),
            logm:float,eta:float,raw_count:int,zhang_max:int,
            failed:wp.array(dtype=wp.uint8),blocked:wp.array(dtype=wp.uint8),
            post_blocked:wp.array(dtype=wp.uint8)):
        e,c=wp.tid()
        # Per-call output must be cleared even for an idempotent already-visited
        # (episode,tick); otherwise the same gain can be returned twice.
        delta[e,c]=0.0
        if last_ep[e]==ep[e] and last_step[e]==step[e]:
            return
        if (failed[e]!=wp.uint8(0) or blocked[e]!=wp.uint8(0) or
            post_blocked[e]!=wp.uint8(0) or s.overflow[e]!=wp.uint8(0)):
            return
        u=_fuse_uq88_fp32_v404(s,e,d.gcs_id,c,int(step[e]),logm,eta,raw_count,zhang_max)[2]
        was=minimum[e,c]
        now=wp.min(was,u)
        delta[e,c]=wp.max(0.0,was-now)
        minimum[e,c]=now

    @wp.kernel
    def update_gcs_info_freeze_fp32_v404(s:NetworkBuffersV67,d:SimDimsV67,
            ep:wp.array(dtype=wp.int32),step:wp.array(dtype=wp.int32),
            last_ep:wp.array(dtype=wp.int32),last_step:wp.array(dtype=wp.int32),
            minimum:wp.array2d(dtype=wp.float32),delta:wp.array2d(dtype=wp.float32),
            logm:float,eta:float,raw_count:int,zhang_max:int,
            failed:wp.array(dtype=wp.uint8),blocked:wp.array(dtype=wp.uint8),
            post_blocked:wp.array(dtype=wp.uint8),ever_confirmed:wp.array2d(dtype=wp.uint8),
            frozen:wp.array2d(dtype=wp.uint8)):
        e,c=wp.tid()
        delta[e,c]=0.0
        if last_ep[e]==ep[e] and last_step[e]==step[e]:return
        if (failed[e]!=wp.uint8(0) or blocked[e]!=wp.uint8(0) or
            post_blocked[e]!=wp.uint8(0) or s.overflow[e]!=wp.uint8(0)):
            return
        if frozen[e,c]!=wp.uint8(0):
            if ever_confirmed[e,c]==wp.uint8(0):
                minimum[e,c]=_fuse_uq88_fp32_v404(s,e,d.gcs_id,c,int(step[e]),logm,eta,raw_count,zhang_max)[2]
                frozen[e,c]=wp.uint8(0)
            return
        u=_fuse_uq88_fp32_v404(s,e,d.gcs_id,c,int(step[e]),logm,eta,raw_count,zhang_max)[2]
        was=minimum[e,c]
        now=wp.min(was,u)
        delta[e,c]=wp.max(0.0,was-now)
        minimum[e,c]=now
        if ever_confirmed[e,c]!=wp.uint8(0):
            frozen[e,c]=wp.uint8(1)

    @wp.kernel
    def _observe_map_fp32_v404(  # S06: semantic pooling (max m_T, min m_F, mean m_U) is a non-simplex actor feature
        net: NetworkBuffersV67, pos: wp.array3d(dtype=wp.float32),
        ep_step: wp.array(dtype=wp.int32), obs: wp.array3d(dtype=wp.float32),
        logm:float, eta: float, ref_age: float,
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
                ds = _fuse_uq88_fp32_v404(net, e, u, cid, now, logm, eta, static_raw_count, zhang_max)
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
    def _observe_map_fp32_v404_unfailed(  # S06: semantic pooling (max m_T, min m_F, mean m_U) is a non-simplex actor feature
        net: NetworkBuffersV67, pos: wp.array3d(dtype=wp.float32),
        ep_step: wp.array(dtype=wp.int32), obs: wp.array3d(dtype=wp.float32),
        logm:float, eta: float, ref_age: float,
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
                ds = _fuse_uq88_fp32_v404(net, e, u, cid, now, logm, eta, static_raw_count, zhang_max)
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
