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
        dx=x1-x0;dy=y1-y0;dz=z1-z0
        lo=float(0.0);hi=float(1.0)
        # Clip against the vertical slab first. Intersection then reduces to
        # the closest XY point on that subsegment; no b*b-4*a*c subtraction.
        if wp.abs(dz)<1.0e-12:
            if z0<0.0 or z0>bh:return 0
        else:
            ta=-z0/dz;tb=(bh-z0)/dz
            lo=wp.max(lo,wp.min(ta,tb));hi=wp.min(hi,wp.max(ta,tb))
            if lo>hi:return 0
        fx=x0-bx;fy=y0-by
        den=dx*dx+dy*dy
        t=lo
        if den>1.0e-12:
            t=wp.clamp(-(fx*dx+fy*dy)/den,lo,hi)
        nx=fx+t*dx;ny=fy+t*dy
        return 1 if nx*nx+ny*ny<=br*br else 0
