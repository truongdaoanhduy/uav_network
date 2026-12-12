"""Pure device geometry and velocity helpers used by the V80 shield."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp
from zhang_xue.gpu.kernels.mission_v79_kernels import _segment_dist2_v79
from zhang_xue.gpu.kernels.rect_geometry_v234 import _segment_hits_rect_xy_v234, _segment_hits_rounded_rect_xy_v394

if HAS_WARP:
    @wp.func
    def _clamp_vel_v80(
        vx_prev: float, vy_prev: float, vx_cmd: float, vy_cmd: float,
        dt_s: float, v_max: float, a_max: float,
    ) -> wp.vec2:
        dvx = vx_cmd - vx_prev
        dvy = vy_cmd - vy_prev
        dv_norm = wp.sqrt(dvx * dvx + dvy * dvy)
        max_dv = a_max * dt_s
        if dv_norm > max_dv and dv_norm > 1.0e-12:
            scale = max_dv / dv_norm
            dvx = dvx * scale
            dvy = dvy * scale
        vx = vx_prev + dvx
        vy = vy_prev + dvy
        v_norm = wp.sqrt(vx * vx + vy * vy)
        if v_norm > v_max and v_norm > 1.0e-12:
            scale_v = v_max / v_norm
            vx = vx * scale_v
            vy = vy * scale_v
        return wp.vec2(vx, vy)

    @wp.func
    def _decode_disk_v215(ax: float, ay: float, mode: int) -> wp.vec2:
        # Only experimental env decoding; mode=0 exactly original V80 logic.
        ax=wp.clamp(ax,-1.0,1.0)
        ay=wp.clamp(ay,-1.0,1.0)
        if mode == 1:
            return wp.vec2(ax * wp.sqrt(wp.max(0.0,1.0-0.5*ay*ay)),
                           ay * wp.sqrt(wp.max(0.0,1.0-0.5*ax*ax)))
        if mode == 2:
            r=wp.sqrt(ax*ax+ay*ay)
            s=wp.max(wp.abs(ax),wp.abs(ay))
            if r>1.0e-12:
                return wp.vec2(ax*(s/r),ay*(s/r))
            return wp.vec2(0.0,0.0)
        if mode == 3:
            if wp.sqrt(ax * ax + ay * ay) < 1.0e-12:
                return wp.vec2(0.0,0.0)
            radius = float(0.0)
            angle = float(0.0)
            if wp.abs(ax)>wp.abs(ay):
                radius=ax
                angle=(3.141592653589793/4.0)*(ay/ax)
            else:
                radius=ay
                angle=(3.141592653589793/2.0)-(3.141592653589793/4.0)*(ax/ay)
            return wp.vec2(radius*wp.cos(angle),radius*wp.sin(angle))
        # EXACT source statements from V214.
        r = wp.sqrt(ax * ax + ay * ay)
        if r > 1.0:
            ax = ax / r
            ay = ay / r
        return wp.vec2(ax, ay)

    @wp.func
    def _geom_physical_flags_v80(
        x: float, y: float, vx: float, vy: float,
        b: wp.array2d(dtype=wp.float32), n_b: int, dt_s: float, b_off: int,
    ) -> int:
        """Exact swept physical geometry detector (1=boundary, 2=building)."""
        nx = x + vx * dt_s
        ny = y + vy * dt_s
        flags = int(0)
        if (x < 9.9999 or x > 990.0001 or y < 9.9999 or y > 990.0001
                or nx < 9.9999 or nx > 990.0001 or ny < 9.9999 or ny > 990.0001):
            flags = flags | 1
        for k in range(n_b):
            radius = b[b_off + k, 2] + 2.0 - 1.0e-6
            fourth=b[b_off+k,3]
            if fourth<0.0:
                if _segment_hits_rounded_rect_xy_v394(x,y,nx,ny,b[b_off+k,0],b[b_off+k,1],b[b_off+k,2],-fourth,2.0-1e-4)!=0:
                    flags=flags|2
                    break
            elif _segment_dist2_v79(x, y, nx, ny, b[b_off + k, 0], b[b_off + k, 1]) < radius * radius:
                flags = flags | 2
                break
        return flags

    @wp.func
    def _pair_min_sep2_v80(
        px: float, py: float, vx: float, vy: float,
        qx: float, qy: float, ux: float, uy: float, dt_s: float,
    ) -> float:
        rx = px - qx
        ry = py - qy
        dx = (vx - ux) * dt_s
        dy = (vy - uy) * dt_s
        denom = wp.max(1.0e-12, dx * dx + dy * dy)
        tau = wp.clamp(-(rx * dx + ry * dy) / denom, 0.0, 1.0)
        mx = rx + tau * dx
        my = ry + tau * dy
        return mx * mx + my * my

    @wp.func
    def _pair_physical_safe_v80(
        px: float, py: float, vx: float, vy: float,
        qx: float, qy: float, ux: float, uy: float,
        safe_d: float, dt_s: float,
    ) -> int:
        """Exact swept-segment pairwise separation detector (CPU trajectory_safety_violations)."""
        thr = safe_d - 1.0e-6
        return 0 if (_pair_min_sep2_v80(px, py, vx, vy, qx, qy, ux, uy, dt_s) < thr * thr) else 1
