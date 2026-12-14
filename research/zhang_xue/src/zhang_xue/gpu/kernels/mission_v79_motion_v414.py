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
    @wp.func
    def _mix_seed_v103(x: int) -> int:
        # S10 fix: uint32 logical right shifts preserve bit 31 and bijectivity at 4096 envs
        h = wp.uint32(x)
        h = h ^ (h >> wp.uint32(16))
        h = h * wp.uint32(73244475)
        h = h ^ (h >> wp.uint32(16))
        return int(h)
    @wp.func
    def _safe_xy_v79(
        x: float, y: float, vx: float, vy: float,
        b: wp.array2d(dtype=wp.float32), n_b: int, a_max: float, b_off: int,
    ) -> int:
        nx = x + vx
        ny = y + vy
        inv2a = 0.5 / wp.max(1.0e-6, a_max)
        v_norm = wp.sqrt(vx * vx + vy * vy)
        if nx - wp.max(0.0, -vx) * v_norm * inv2a < 9.9999:
            return 0
        if nx + wp.max(0.0, vx) * v_norm * inv2a > 990.0001:
            return 0
        if ny - wp.max(0.0, -vy) * v_norm * inv2a < 9.9999:
            return 0
        if ny + wp.max(0.0, vy) * v_norm * inv2a > 990.0001:
            return 0
        for k in range(n_b):
            bx = b[b_off + k, 0]
            by = b[b_off + k, 1]
            fourth = b[b_off + k, 3]
            radius = b[b_off + k, 2] + 2.0
            if fourth < 0.0:
                hy = -fourth
                if _segment_hits_rounded_rect_xy_v394(x,y,nx,ny,bx,by,b[b_off+k,2],hy,2.0)!=0:
                    return 0
                nearest=_rect_nearest_xy_v234(nx,ny,bx,by,b[b_off+k,2],hy)
                dx_b=nearest[0]-nx
                dy_b=nearest[1]-ny
                radius=2.0
            else:
                if _segment_dist2_v79(x, y, nx, ny, bx, by) <= radius * radius:
                    return 0
                dx_b = bx - nx
                dy_b = by - ny
            dist_b = wp.sqrt(dx_b * dx_b + dy_b * dy_b)
            if dist_b > 1.0e-6:
                v_toward = wp.max(0.0, (vx * dx_b + vy * dy_b) / dist_b)
                if dist_b - radius < v_toward * v_toward * inv2a:
                    return 0
        return 1
    @wp.func
    def _pair_safe_v79(
        px: float, py: float, vx: float, vy: float,
        qx: float, qy: float, ux: float, uy: float,
        safe_d: float, a_max: float,
    ) -> int:
        rx = px - qx
        ry = py - qy
        dx = vx - ux
        dy = vy - uy
        denom = wp.max(1.0e-9, dx * dx + dy * dy)
        alpha = wp.clamp(-(rx * dx + ry * dy) / denom, 0.0, 1.0)
        mx = rx + alpha * dx
        my = ry + alpha * dy
        if mx * mx + my * my < safe_d * safe_d:
            return 0
        end_x = rx + dx
        end_y = ry + dy
        dist_end = wp.sqrt(end_x * end_x + end_y * end_y)
        if dist_end > 1.0e-6:
            v_close = wp.max(0.0, -(end_x * dx + end_y * dy) / dist_end)
            if dist_end - safe_d < (v_close * v_close) / wp.max(1.0e-6, 2.0 * a_max):
                return 0
        return 1
    @wp.func
    def _move_lane_v414(e:int,
        pos: wp.array3d(dtype=wp.float32), vel: wp.array3d(dtype=wp.float32),
        cand: wp.array3d(dtype=wp.float32), v_safe: wp.array3d(dtype=wp.float32),
        pos_xy: wp.array3d(dtype=wp.float32), battery: wp.array2d(dtype=wp.float32),
        battery_comp: wp.array2d(dtype=wp.float32),
        b: wp.array2d(dtype=wp.float32), n_b: int, b_stride: int, net: NetworkBuffersV67,
        failed: wp.array(dtype=wp.uint8), safety_reason: wp.array(dtype=wp.uint8),
        unsafe_mask: wp.array2d(dtype=wp.uint8),
        intervention: wp.array(dtype=wp.float32), v_max: float, a_max: float,
        safe_d: float, pa_dc_w: float,
    ):
        """Two-phase collision-safe motion (no in-place pos overwrite during pair checks)."""
        if failed[e] != wp.uint8(0):
            intervention[e]=0.0
            return
        interventions = float(0.0)
        geometry_bad = int(0)
        pair_bad = int(0)
        # Phase 1: determine v_safe for every UAV using frozen old pos[e, :]
        for u in range(N_UAV):
            unsafe_mask[e, u] = wp.uint8(0)
            if battery[e, u] <= 0.0:
                battery_comp[e,u]=0.0
                v_safe[e, u, 0] = 0.0
                v_safe[e, u, 1] = 0.0
                net.radio_alive[e, u] = wp.uint8(0)
                continue
            px = pos[e, u, 0]
            py = pos[e, u, 1]
            vx = cand[e, u, 0]
            vy = cand[e, u, 1]
            safe = _safe_xy_v79(px, py, vx, vy, b, n_b, a_max, e * b_stride)
            for peer in range(N_UAV):
                if peer == u:
                    continue
                ux = 0.0 if battery[e, peer] <= 0.0 else (v_safe[e, peer, 0] if peer < u else cand[e, peer, 0])
                uy = 0.0 if battery[e, peer] <= 0.0 else (v_safe[e, peer, 1] if peer < u else cand[e, peer, 1])
                if _pair_safe_v79(px, py, vx, vy, pos[e, peer, 0], pos[e, peer, 1], ux, uy, safe_d, a_max) == 0:
                    safe = 0
            if safe == 0:
                ox = vel[e, u, 0]
                oy = vel[e, u, 1]
                vv = wp.sqrt(ox * ox + oy * oy)
                ratio = wp.max(0.0, vv - a_max) / wp.max(1.0e-10, vv)
                vx = ox * ratio
                vy = oy * ratio
                dvx = cand[e, u, 0] - vx
                dvy = cand[e, u, 1] - vy
                interventions += wp.sqrt(dvx * dvx + dvy * dvy) / wp.max(1.0e-6, v_max)
            v_safe[e, u, 0] = vx
            v_safe[e, u, 1] = vy
        # Phase 2: check buildings only for live UAVs, then ALL pairs,
        # including a lower-index dead, physically stationary obstacle.
        for u in range(N_UAV):
            if battery[e,u]<=0.0:
                continue
            if _safe_xy_v79(pos[e,u,0],pos[e,u,1],v_safe[e,u,0],v_safe[e,u,1],b,n_b,a_max,e*b_stride)==0:
                failed[e]=wp.uint8(1)
                geometry_bad=1
                unsafe_mask[e,u]=wp.uint8(1)
        for u in range(N_UAV):
            for peer in range(u+1,N_UAV):
                live_u=battery[e,u]>0.0
                live_peer=battery[e,peer]>0.0
                if not (live_u or live_peer):
                    continue
                vx_u=v_safe[e,u,0] if live_u else 0.0
                vy_u=v_safe[e,u,1] if live_u else 0.0
                vx_peer=v_safe[e,peer,0] if live_peer else 0.0
                vy_peer=v_safe[e,peer,1] if live_peer else 0.0
                if _pair_safe_v79(pos[e,u,0],pos[e,u,1],vx_u,vy_u,
                                  pos[e,peer,0],pos[e,peer,1],vx_peer,vy_peer,safe_d,a_max)==0:
                    failed[e]=wp.uint8(1)
                    pair_bad=1
                    if live_u:unsafe_mask[e,u]=wp.uint8(1)
                    if live_peer:unsafe_mask[e,peer]=wp.uint8(1)
        # Bitmask: 1=building/boundary unsafe, 2=UAV-to-UAV unsafe.
        safety_reason[e] = wp.uint8(geometry_bad + 2 * pair_bad)
        # Fail-closed terminal rollback: the post-shield check is NOT a formal
        # as colliding. This emergency state rollback is deliberately NOT counted
        if failed[e] != wp.uint8(0):
            for u in range(N_UAV):
                vel[e, u, 0] = 0.0
                vel[e, u, 1] = 0.0
            intervention[e] = interventions
            return
        # Phase 3: commit positions, velocities, and Zeng 2019 energy + exact PA power
        for u in range(N_UAV):
            if battery[e, u] <= 0.0:
                vel[e, u, 0] = 0.0
                vel[e, u, 1] = 0.0
                continue
            vx = v_safe[e, u, 0]
            vy = v_safe[e, u, 1]
            vel[e, u, 0] = vx
            vel[e, u, 1] = vy
            pos[e, u, 0] = pos[e, u, 0] + vx
            pos[e, u, 1] = pos[e, u, 1] + vy
            pos_xy[e, u, 0] = pos[e, u, 0]
            pos_xy[e, u, 1] = pos[e, u, 1]
            v = wp.sqrt(vx * vx + vy * vy)
            x = v * v / (2.0 * 4.03 * 4.03)
            p_blade = 79.86 * (1.0 + 3.0 * v * v / 14400.0)
            p_ind = 88.63 * wp.sqrt(1.0 / (wp.sqrt(1.0 + x * x) + x))
            p_par = 0.5 * 0.6 * 1.225 * 0.05 * 0.503 * v * v * v
            air_s = wp.float32(net.tx_airtime[e, u]) / 1.0e6
            # S09 Kahan compensated subtraction preserves sub-ULP RF PA energy over 900 steps
            step_j = (p_blade + p_ind + p_par + 15.0) + pa_dc_w * air_s
            debit_battery_v388(battery,battery_comp,e,u,step_j)
            if battery[e, u] <= 0.0:
                net.radio_alive[e, u] = wp.uint8(0)
                vel[e, u, 0] = 0.0
                vel[e, u, 1] = 0.0
        intervention[e] = interventions


    @wp.kernel
    def _move_v79(
        pos: wp.array3d(dtype=wp.float32), vel: wp.array3d(dtype=wp.float32),
        cand: wp.array3d(dtype=wp.float32), v_safe: wp.array3d(dtype=wp.float32),
        pos_xy: wp.array3d(dtype=wp.float32), battery: wp.array2d(dtype=wp.float32),
        battery_comp: wp.array2d(dtype=wp.float32),
        b: wp.array2d(dtype=wp.float32), n_b: int, b_stride: int, net: NetworkBuffersV67,
        failed: wp.array(dtype=wp.uint8), safety_reason: wp.array(dtype=wp.uint8),
        unsafe_mask: wp.array2d(dtype=wp.uint8),
        intervention: wp.array(dtype=wp.float32), v_max: float, a_max: float,
        safe_d: float, pa_dc_w: float,
    ):
        e=wp.tid()
        _move_lane_v414(e,pos,vel,cand,v_safe,pos_xy,battery,battery_comp,b,n_b,b_stride,net,failed,safety_reason,unsafe_mask,intervention,v_max,a_max,safe_d,pa_dc_w)

    @wp.kernel
    def _move_active_v414(
        pos: wp.array3d(dtype=wp.float32), vel: wp.array3d(dtype=wp.float32),
        cand: wp.array3d(dtype=wp.float32), v_safe: wp.array3d(dtype=wp.float32),
        pos_xy: wp.array3d(dtype=wp.float32), battery: wp.array2d(dtype=wp.float32),
        battery_comp: wp.array2d(dtype=wp.float32),
        b: wp.array2d(dtype=wp.float32), n_b: int, b_stride: int, net: NetworkBuffersV67,
        failed: wp.array(dtype=wp.uint8), safety_reason: wp.array(dtype=wp.uint8),
        unsafe_mask: wp.array2d(dtype=wp.uint8),
        intervention: wp.array(dtype=wp.float32), v_max: float, a_max: float,
        safe_d: float, pa_dc_w: float, blocked:wp.array(dtype=wp.uint8),
    ):
        e=wp.tid()
        if blocked[e]!=wp.uint8(0):return
        _move_lane_v414(e,pos,vel,cand,v_safe,pos_xy,battery,battery_comp,b,n_b,b_stride,net,failed,safety_reason,unsafe_mask,intervention,v_max,a_max,safe_d,pa_dc_w)

    @wp.kernel
    def candidate_v79_v414(act:wp.array3d(dtype=wp.float32),vel:wp.array3d(dtype=wp.float32),
        cand:wp.array3d(dtype=wp.float32),blocked:wp.array(dtype=wp.uint8),vmax:float,amax:float):
        e,u=wp.tid()
        if blocked[e]!=wp.uint8(0):return
        x=wp.clamp(act[e,u,0],-1.0,1.0)*vmax
        y=wp.clamp(act[e,u,1],-1.0,1.0)*vmax
        m=wp.sqrt(x*x+y*y)
        if m>vmax:x=x*vmax/m;y=y*vmax/m
        dx=x-vel[e,u,0];dy=y-vel[e,u,1]
        accel=wp.sqrt(dx*dx+dy*dy)
        if accel>amax:dx=dx*amax/accel;dy=dy*amax/accel
        vx=vel[e,u,0]+dx;vy=vel[e,u,1]+dy
        speed=wp.sqrt(vx*vx+vy*vy)
        if speed>vmax:vx=vx*vmax/speed;vy=vy*vmax/speed
        cand[e,u,0]=vx;cand[e,u,1]=vy
