"""Dominant-roof approximation using ITU-R P.526-16 §4.1 single-edge loss.

Project rectangular roofs onto the vertical TX/RX profile, sample the entry
and exit roof edges and use only the largest loss. This is a simplified
outdoor diffraction sensitivity model, not a multi-edge solver or calibration.
"""
from __future__ import annotations

import math
from zhang_xue.environment.rect_geometry_v234 import rectangle_height_m
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

WAVELENGTH_M = 299_792_458.0 / 2.4e9


def knife_edge_db(v: float) -> float:
    if v <= -0.78:
        return 0.0
    x = v - 0.1
    return max(0.0, 6.9 + 20.0 * math.log10(math.sqrt(x*x + 1.0) + x))


def roof_loss_rect_db(p0, p1, building) -> float:
    bx, by, hx, neg_hy = map(float, building[:4])
    if neg_hy >= 0:
        raise ValueError("rooftop model requires rectangular buildings")
    roof = rectangle_height_m(building)
    x,y,z = map(float,p0)
    dx,dy,dz = (float(p1[i])-q for i,q in enumerate((x,y,z)))
    dist=math.hypot(dx,dy)
    if dist<=1e-6:
        return 0.0
    t0,t1=-math.inf,math.inf
    for p,d,c,h in ((x,dx,bx,hx),(y,dy,by,-neg_hy)):
        if abs(d)<1e-6:
            if p<=c-h or p>=c+h:
                return 0.0
        else:
            a,b=sorted(((c-h-p)/d,(c+h-p)/d))
            t0,t1=max(t0,a),min(t1,b)
    if min(1.0,t1)-max(0.0,t0)<=1e-6:
        return 0.0
    out=0.0
    for t in (t0,t1):
        if 0.0<t<1.0:
            d1,d2=max(0.01,dist*t),max(0.01,dist*(1.0-t))
            v=(roof-z-t*dz)*math.sqrt(2.0*(d1+d2)/(WAVELENGTH_M*d1*d2))
            out=max(out,knife_edge_db(v))
    return out


if HAS_WARP:
    @wp.func
    def _roof_edge_v250(t:float,d:float,z:float,dz:float,roof:float)->float:
        if t<=0.0 or t>=1.0:
            return 0.0
        d1=wp.max(0.01,d*t)
        d2=wp.max(0.01,d*(1.0-t))
        v=(roof-z-t*dz)*wp.sqrt(2.0*(d1+d2)/(float(WAVELENGTH_M)*d1*d2))
        if v<=-0.78:
            return 0.0
        x=v-0.1
        return wp.max(0.0,6.9+20.0*wp.log10(wp.sqrt(x*x+1.0)+x))

    @wp.func
    def _roof_loss_rect_v250(x:float,y:float,z:float,dx:float,dy:float,dz:float,
                            d:float,bx:float,by:float,hx:float,hy:float,roof:float)->float:
        if d<=1.0e-6:
            return 0.0
        t0=float(-1.0e20)
        t1=float(1.0e20)
        if wp.abs(dx)<1.0e-6:
            if x<=bx-hx or x>=bx+hx:
                return 0.0
        else:
            a=(bx-hx-x)/dx
            b=(bx+hx-x)/dx
            t0=wp.max(t0,wp.min(a,b))
            t1=wp.min(t1,wp.max(a,b))
        if wp.abs(dy)<1.0e-6:
            if y<=by-hy or y>=by+hy:
                return 0.0
        else:
            a=(by-hy-y)/dy
            b=(by+hy-y)/dy
            t0=wp.max(t0,wp.min(a,b))
            t1=wp.min(t1,wp.max(a,b))
        if wp.min(1.0,t1)-wp.max(0.0,t0)<=1.0e-6:
            return 0.0
        return wp.max(_roof_edge_v250(t0,d,z,dz,roof),_roof_edge_v250(t1,d,z,dz,roof))
