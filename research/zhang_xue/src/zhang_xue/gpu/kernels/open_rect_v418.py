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
        left=cx-hx;right=cx+hx
        bottom=cy-hy;top=cy+hy
        if dx==0.0:
            if x0<=left or x0>=right:return 0
        else:
            a=(left-x0)/dx
            b=(right-x0)/dx
            enter=wp.max(enter,wp.min(a,b))
            leave=wp.min(leave,wp.max(a,b))
        if dy==0.0:
            if y0<=bottom or y0>=top:return 0
        else:
            a=(bottom-y0)/dy
            b=(top-y0)/dy
            enter=wp.max(enter,wp.min(a,b))
            leave=wp.min(leave,wp.max(a,b))
        return 1 if enter<leave else 0
