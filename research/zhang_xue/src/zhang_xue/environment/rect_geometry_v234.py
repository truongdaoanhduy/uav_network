"""V234 physical rectangle footprint with backward-compatible 4-column storage.

Cylinder legacy: (cx, cy, radius > 0, height > 0).
Rectangular prism V234: (cx, cy, half_width > 0, -half_length < 0);
its default vertical interval is [0,75] m; optional column five is roof height.
The sign discriminator prevents
hidden changes to V157-V233 kernels/tuple dimensions. Code must decode before
using raw building columns; negative fourth component is NOT a negative height.
"""
from __future__ import annotations
import math


def is_rectangle(b) -> bool:
    return float(b[3]) < 0.0


def rectangle_height_m(b) -> float:
    """Read optional explicit roof height, preserving legacy 4-column rows."""
    return float(b[4]) if len(b) >= 5 else 75.0


def contains_building_xy(x:float,y:float,b) -> bool:
    cx,cy,a,v=(float(z) for z in b[:4])
    if v < 0:
        return abs(x-cx)<=a and abs(y-cy)<=-v
    return (x-cx)**2+(y-cy)**2<=a*a


def rect_point_distance(x:float,y:float,b) -> float:
    cx,cy,hx,neg_hy=(float(z) for z in b[:4])
    if neg_hy >= 0:
        raise ValueError('not a V234 rectangle')
    return math.hypot(max(abs(x-cx)-hx,0.0),max(abs(y-cy)+neg_hy,0.0))


def segment_box_hit(p0,p1,b,margin:float=0.0) -> bool:
    """3D slab intersection against upright AABB; supports 2D endpoints too."""
    cx,cy,hx,neg_hy=(float(z) for z in b[:4])
    if neg_hy >= 0:raise ValueError('not V234 rectangle')
    a,b0=list(p0),list(p1)
    dimensions=[(cx-hx-margin,cx+hx+margin),
                (cy+neg_hy-margin,cy-neg_hy+margin)]
    if len(a)>2 and len(b0)>2:
        dimensions.append((0.0, rectangle_height_m(b)))
    t0,t1=0.0,1.0
    for axis,(lo,hi) in enumerate(dimensions):
        delta=float(b0[axis])-float(a[axis])
        if abs(delta)<1e-12:
            if float(a[axis])<lo or float(a[axis])>hi:return False
            continue
        near=(lo-float(a[axis]))/delta;far=(hi-float(a[axis]))/delta
        if near>far: near,far=far,near
        t0=max(t0,near);t1=min(t1,far)
        if t0>t1:return False
    return True


def building_segment_hits(p0,p1,b,margin:float=0.0) -> bool:
    if is_rectangle(b): return segment_box_hit(p0,p1,b,margin)
    cx,cy,r,h=b
    if len(p0)>2 and len(p1)>2:
        from zhang_xue.communication.common import segment_hits_cylinder_3d_fp32
        return segment_hits_cylinder_3d_fp32(p0,p1,cx,cy,r+margin,h)
    import numpy as np
    xy0=np.asarray(p0,dtype=float)[:2];xy1=np.asarray(p1,dtype=float)[:2]
    dv=xy1-xy0;den=max(float(np.dot(dv,dv)),1e-12)
    alpha=max(0.,min(1.,float(np.dot(np.array([cx,cy])-xy0,dv))/den))
    near=xy0+alpha*dv
    return math.hypot(float(near[0]-cx),float(near[1]-cy))<=r+margin
