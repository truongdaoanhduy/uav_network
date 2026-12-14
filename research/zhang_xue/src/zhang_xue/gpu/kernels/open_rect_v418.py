"""Strict interior sweep for an exactly boundary-starting FP32 trajectory."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    @wp.func
    def segment_hits_open_rect_v418(x0:float,y0:float,x1:float,y1:float,
                                   cx:float,cy:float,hx:float,hy:float)->int:
        enter=0.0
        leave=1.0
        dx=x1-x0
        dy=y1-y0
        sx=x0-cx
        sy=y0-cy
        if wp.abs(dx)<=1.e-8:
            if wp.abs(sx)>=hx:return 0
        else:
            a=(-hx-sx)/dx
            b=(hx-sx)/dx
            enter=wp.max(enter,wp.min(a,b))
            leave=wp.min(leave,wp.max(a,b))
        if wp.abs(dy)<=1.e-8:
            if wp.abs(sy)>=hy:return 0
        else:
            a=(-hy-sy)/dy
            b=(hy-sy)/dy
            enter=wp.max(enter,wp.min(a,b))
            leave=wp.min(leave,wp.max(a,b))
        return 1 if enter<leave else 0
