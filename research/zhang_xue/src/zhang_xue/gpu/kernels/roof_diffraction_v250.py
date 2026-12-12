"""Single dominant roof diffraction, 3D slant corrected, ITU-R P.526 approximation.

Not a multi-edge or calibrated city attenuation model; deliberately opt-in.
"""
from __future__ import annotations
import math
from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE as _US
from zhang_xue.environment.rect_geometry_v234 import rectangle_height_m
from zhang_xue.gpu.state_v67 import HAS_WARP,wp
WAVELENGTH_M:float=float(_US['light_speed_m_s'])/float(_US['frequency_hz'])


def knife_edge_db(v:float)->float:
    if v<=-0.78:return 0.0
    x=v-0.1
    return max(0.,6.9+20.*math.log10(math.sqrt(x*x+1.)+x))


def _roof_edge_3d_db(t:float,horiz:float,slant:float,z:float,dz:float,roof:float)->float:
    if t<=0.0 or t>=1.0 or slant<=1.e-6:return 0.
    d1=max(.01,slant*t);d2=max(.01,slant*(1.0-t))
    h_perp=(roof-z-t*dz)*(horiz/slant)
    v=h_perp*math.sqrt(2.*(d1+d2)/(WAVELENGTH_M*d1*d2))
    return knife_edge_db(v)


def _interior_footprint_db(z:float,dz:float,slant:float,roof:float)->float:
    low=min(z,z+dz);high=max(z,z+dz)
    if low>=roof or high<0.:return 0.
    d_half=max(.01,.5*slant)
    v=(roof-low)*math.sqrt(4.0/(WAVELENGTH_M*d_half))
    return knife_edge_db(v)


def roof_loss_rect_db(p0,p1,building)->float:
    bx,by,hx,neg_hy=map(float,building[:4])
    if neg_hy>=0.:raise ValueError('rooftop model requires rectangular buildings')
    hy=-neg_hy
    roof=rectangle_height_m(building)
    x,y,z=map(float,p0)
    dx,dy,dz=(float(p1[i])-q for i,q in enumerate((x,y,z)))
    horiz=math.hypot(dx,dy)
    slant=math.sqrt(horiz*horiz+dz*dz)
    if slant<=1.e-6:return 0.
    if horiz<=1.e-6:
        if x<bx-hx or x>bx+hx or y<by-hy or y>by+hy:return 0.
        return _interior_footprint_db(z,dz,slant,roof)
    t0,t1=-math.inf,math.inf
    for val,change,center,half in ((x,dx,bx,hx),(y,dy,by,hy)):
        if abs(change)<1.e-6:
            if val<center-half or val>center+half:return 0.
        else:
            a,b=sorted(((center-half-val)/change,(center+half-val)/change))
            t0,t1=max(t0,a),min(t1,b)
    if min(1.,t1)-max(0.,t0)<=1.e-6:return 0.
    if t0<=0. and t1>=1.:return _interior_footprint_db(z,dz,slant,roof)
    return max(_roof_edge_3d_db(t0,horiz,slant,z,dz,roof),
               _roof_edge_3d_db(t1,horiz,slant,z,dz,roof))

if HAS_WARP:
    @wp.func
    def _knife_edge_wp_v394(v:float)->float:
        if v<=-0.78:return 0.0
        xv=v-0.1
        return wp.max(0.,6.9+20.*wp.log10(wp.sqrt(xv*xv+1.)+xv))

    @wp.func
    def _roof_edge_v250(t:float,horiz:float,slant:float,z:float,dz:float,roof:float)->float:
        if t<=0. or t>=1. or slant<=1.e-6:return 0.
        d1=wp.max(.01,slant*t);d2=wp.max(.01,slant*(1.-t))
        perp=(roof-z-t*dz)*(horiz/slant)
        v=perp*wp.sqrt(2.*(d1+d2)/(float(WAVELENGTH_M)*d1*d2))
        return _knife_edge_wp_v394(v)

    @wp.func
    def _roof_loss_rect_v250(x:float,y:float,z:float,dx:float,dy:float,dz:float,
                             d:float,bx:float,by:float,hx:float,hy:float,roof:float)->float:
        slant=wp.sqrt(d*d+dz*dz)
        if slant<=1.e-6:return 0.
        if d<=1.e-6:
            if x<bx-hx or x>bx+hx or y<by-hy or y>by+hy:return 0.
            low=wp.min(z,z+dz)
            if low>=roof or wp.max(z,z+dz)<0.:return 0.
            half=wp.max(.01,.5*slant)
            return _knife_edge_wp_v394((roof-low)*wp.sqrt(4./(float(WAVELENGTH_M)*half)))
        t0=float(-1.e20);t1=float(1.e20)
        if wp.abs(dx)<1.e-6:
            if x<bx-hx or x>bx+hx:return 0.
        else:
            a=(bx-hx-x)/dx;b=(bx+hx-x)/dx
            t0=wp.max(t0,wp.min(a,b));t1=wp.min(t1,wp.max(a,b))
        if wp.abs(dy)<1.e-6:
            if y<by-hy or y>by+hy:return 0.
        else:
            a=(by-hy-y)/dy;b=(by+hy-y)/dy
            t0=wp.max(t0,wp.min(a,b));t1=wp.min(t1,wp.max(a,b))
        if wp.min(1.,t1)-wp.max(0.,t0)<=1.e-6:return 0.
        if t0<=0. and t1>=1.:
            low=wp.min(z,z+dz)
            if low>=roof or wp.max(z,z+dz)<0.:return 0.
            half=wp.max(.01,.5*slant)
            return _knife_edge_wp_v394((roof-low)*wp.sqrt(4./(float(WAVELENGTH_M)*half)))
        return wp.max(_roof_edge_v250(t0,d,slant,z,dz,roof),
                      _roof_edge_v250(t1,d,slant,z,dz,roof))
