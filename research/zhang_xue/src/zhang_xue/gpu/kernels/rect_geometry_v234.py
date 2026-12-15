"""Warp 2D AABB and 3D cuboid intersections for V234 tagged building tuples.

A V234 building is (center_x, center_y, half_width, NEGATIVE half_length).
A legacy cylinder has positive height as its fourth value.  Rectangles are
75m tall by default; explicit-height rows can supply a fifth value.
"""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    @wp.func
    def _segment_hits_rect_xy_v234(
        x0: float, y0: float, x1: float, y1: float,
        cx: float, cy: float, hw: float, hh: float,
    ) -> int:
        # Liang–Barsky slab clipping for swept point versus rectangular AABB.
        tx0 = 0.0
        tx1 = 1.0
        dx = x1 - x0
        dy = y1 - y0
        rx0 = x0 - cx
        ry0 = y0 - cy
        if wp.abs(dx) < 1.0e-9:
            if wp.abs(rx0) > hw:
                return 0
        else:
            lo = (-hw - rx0) / dx
            hi = (hw - rx0) / dx
            tx0 = wp.max(tx0,wp.min(lo,hi))
            tx1 = wp.min(tx1,wp.max(lo,hi))
            if tx0 > tx1:
                return 0
        if wp.abs(dy) < 1.0e-9:
            if wp.abs(ry0) > hh:
                return 0
        else:
            lo = (-hh - ry0) / dy
            hi = (hh - ry0) / dy
            tx0 = wp.max(tx0,wp.min(lo,hi))
            tx1 = wp.min(tx1,wp.max(lo,hi))
            if tx0 > tx1:
                return 0
        return 1

    @wp.func
    def _segment_corner_dist2_v394(x0:float,y0:float,x1:float,y1:float,cx:float,cy:float)->float:
        dx=x1-x0
        dy=y1-y0
        den=wp.max(1.0e-12,dx*dx+dy*dy)
        t=wp.clamp(((cx-x0)*dx+(cy-y0)*dy)/den,0.0,1.0)
        ex=x0+t*dx-cx
        ey=y0+t*dy-cy
        return ex*ex+ey*ey

    @wp.func
    def _segment_hits_rounded_rect_xy_v394(
        x0:float,y0:float,x1:float,y1:float,
        cx:float,cy:float,hw:float,hh:float,margin:float,
    )->int:
        # Exact 2D Minkowski sum: rectangle swept by a radius-margin disk.
        if _segment_hits_rect_xy_v234(x0,y0,x1,y1,cx,cy,hw+margin,hh+margin)==0:
            return 0
        if margin<=0.0 or _segment_hits_rect_xy_v234(x0,y0,x1,y1,cx,cy,hw,hh)!=0:
            return 1
        r2=margin*margin
        dx0=wp.max(wp.abs(x0-cx)-hw,0.0)
        dy0=wp.max(wp.abs(y0-cy)-hh,0.0)
        if dx0*dx0+dy0*dy0<=r2:
            return 1
        dx1=wp.max(wp.abs(x1-cx)-hw,0.0)
        dy1=wp.max(wp.abs(y1-cy)-hh,0.0)
        if dx1*dx1+dy1*dy1<=r2:
            return 1
        if (_segment_corner_dist2_v394(x0,y0,x1,y1,cx-hw,cy-hh)<=r2 or
            _segment_corner_dist2_v394(x0,y0,x1,y1,cx+hw,cy-hh)<=r2 or
            _segment_corner_dist2_v394(x0,y0,x1,y1,cx-hw,cy+hh)<=r2 or
            _segment_corner_dist2_v394(x0,y0,x1,y1,cx+hw,cy+hh)<=r2):
            return 1
        return 0

    @wp.func
    def _segment_hits_rect3d_height_v251(
        x0: float, y0: float, z0: float,
        x1: float, y1: float, z1: float,
        cx: float, cy: float, hw: float, hh: float, height: float,
    ) -> int:
        if _segment_hits_rect_xy_v234(x0,y0,x1,y1,cx,cy,hw,hh)==0:
            return 0
        t0 = 0.0
        t1 = 1.0
        dx = x1-x0
        dy = y1-y0
        dz = z1-z0
        rx0 = x0-cx
        ry0 = y0-cy
        if wp.abs(dx) >= 1.0e-9:
            a=(-hw-rx0)/dx
            b=(hw-rx0)/dx
            t0=wp.max(t0,wp.min(a,b))
            t1=wp.min(t1,wp.max(a,b))
        if wp.abs(dy) >= 1.0e-9:
            a=(-hh-ry0)/dy
            b=(hh-ry0)/dy
            t0=wp.max(t0,wp.min(a,b))
            t1=wp.min(t1,wp.max(a,b))
        if wp.abs(dz) >= 1.0e-9:
            a=(-z0)/dz
            b=(height-z0)/dz
            t0=wp.max(t0,wp.min(a,b))
            t1=wp.min(t1,wp.max(a,b))
        elif z0<0.0 or z0>height:
            return 0
        if t0 <= t1:
            return 1
        return 0

    @wp.func
    def _segment_hits_rect3d_v234(
        x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
        cx: float, cy: float, hw: float, hh: float,
    ) -> int:
        return _segment_hits_rect3d_height_v251(x0,y0,z0,x1,y1,z1,cx,cy,hw,hh,75.0)

    @wp.func
    def _rectangle_height_v251(buildings: wp.array2d(dtype=wp.float32), row: int) -> float:
        if buildings.shape[1] == 5:
            return buildings[row,4]
        return 75.0

    @wp.func
    def _rect_nearest_xy_v234(x:float,y:float,bx:float,by:float,hx:float,hy:float)->wp.vec2:
        return wp.vec2(wp.clamp(x,bx-hx,bx+hx), wp.clamp(y,by-hy,by+hy))
