"""Unchanged finite segment geometry helpers extracted from V79."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.func
    def _segment_dist2_v79(x0: float, y0: float, x1: float, y1: float, cx: float, cy: float) -> float:
        dx = x1 - x0
        dy = y1 - y0
        den = wp.max(1.0e-12, dx * dx + dy * dy)
        t = wp.clamp(((cx - x0) * dx + (cy - y0) * dy) / den, 0.0, 1.0)
        ax = x0 + t * dx - cx
        ay = y0 + t * dy - cy
        return ax * ax + ay * ay
    @wp.func
    def _segment_hits_cylinder_3d_v79(
        x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
        bx: float, by: float, br: float, bh: float,
    ) -> int:
        dx = x1 - x0
        dy = y1 - y0
        dz = z1 - z0
        fx = x0 - bx
        fy = y0 - by
        a = dx * dx + dy * dy
        if a < 1.0e-9:
            if fx * fx + fy * fy <= br * br and wp.min(z0, z1) <= bh and wp.max(z0, z1) >= 0.0:
                return 1
            return 0
        bb = 2.0 * (fx * dx + fy * dy)
        cc = fx * fx + fy * fy - br * br
        disc = bb * bb - 4.0 * a * cc
        if disc < 0.0:
            return 0
        sd = wp.sqrt(disc)
        t_lo = wp.max(0.0, wp.min((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
        t_hi = wp.min(1.0, wp.max((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
        if t_lo <= t_hi:
            z_lo = z0 + t_lo * dz
            z_hi = z0 + t_hi * dz
            if wp.min(z_lo, z_hi) <= bh and wp.max(z_lo, z_hi) >= 0.0:
                return 1
        return 0

