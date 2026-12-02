"""V215 mathematical test oracle for experimental action decoders.

Mapping is SQUARE -> unit DISK and is separate from the state-dependent 66-way
safety shield. Mapping one-to-one does NOT guarantee overall env one-to-one.
"""
from __future__ import annotations

import numpy as np


DISK_MODES={"legacy":0,"elliptical":1,"gauge":2,"concentric":3}


def square_to_disk(xy, mode=0):
    a=np.asarray(xy,dtype=np.float64)
    if a.shape[-1] != 2 or not np.isfinite(a).all():raise ValueError("Expected finite XY (...,2)")
    if type(mode) is not int or mode not in (0,1,2,3):raise ValueError("Unknown disk decoder")
    v=np.clip(a,-1.,1.)
    x,y=v[...,0],v[...,1]
    r=np.hypot(x,y)
    if mode==0:
        scale=np.maximum(r,1.)
        u,w=x/scale,y/scale
    elif mode==1:
        u=x*np.sqrt(np.maximum(0.,1.-y*y*.5))
        w=y*np.sqrt(np.maximum(0.,1.-x*x*.5))
    elif mode==2:
        norm=np.maximum(np.abs(x),np.abs(y))
        scale=np.divide(norm,r,out=np.zeros_like(norm),where=r>1e-12)
        u,w=x*scale,y*scale
    else:
        gt=np.abs(x)>np.abs(y)
        sx=np.where(np.abs(x)>1e-12,x,1.)
        sy=np.where(np.abs(y)>1e-12,y,1.)
        angle=np.where(gt,(np.pi/4)*(y/sx),(np.pi/2)-(np.pi/4)*(x/sy))
        radial=np.where(gt,x,y)
        u=np.where(r<1e-12,0.,radial*np.cos(angle))
        w=np.where(r<1e-12,0.,radial*np.sin(angle))
    return np.stack([u,w],axis=-1)


def disk_excess(xy, weight=.1, squared=False):
    if not (0<=weight<=2):raise ValueError("0<=weight<=2")
    clipped=np.clip(np.asarray(xy,dtype=np.float64),-1,1)
    excess=np.maximum(np.linalg.norm(clipped,axis=-1)-1.,0.)
    if squared:excess=excess**2
    return weight*excess.sum(axis=-1)


def inverse_elliptical(uv):
    v=np.asarray(uv,dtype=np.float64)
    u,w=v[...,0],v[...,1]
    c=2.*np.sqrt(2.)
    xp=np.sqrt(np.maximum(0,2+u*u-w*w+c*u))
    xn=np.sqrt(np.maximum(0,2+u*u-w*w-c*u))
    yp=np.sqrt(np.maximum(0,2-u*u+w*w+c*w))
    yn=np.sqrt(np.maximum(0,2-u*u+w*w-c*w))
    return np.stack([np.clip(.5*(xp-xn),-1,1),np.clip(.5*(yp-yn),-1,1)],axis=-1)
