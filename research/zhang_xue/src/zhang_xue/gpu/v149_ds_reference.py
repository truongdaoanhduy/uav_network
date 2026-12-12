"""V149 DS high-conflict stable NUMERICAL REFERENCE, not a Warp kernel.
Count-capping and Yager fallback are research variants requiring ablation.
Default V103 physics and observation belief kernel are unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class StableDSOptions:
    r_pos:float=.8
    r_neg:float=.8
    n_eff_cap:int|None=None
    yager_threshold:float|None=None
    def __post_init__(self):
        if not (0<self.r_pos<1 and 0<self.r_neg<1):raise ValueError('mass parameters')
        if self.n_eff_cap is not None and not (type(self.n_eff_cap) is int and 1<=self.n_eff_cap<=65535):
            raise ValueError('cap must be None or positive uint16 integer')
        if self.yager_threshold is not None and not (0<self.yager_threshold<1):raise ValueError('Yager threshold')


def ds_counts_stable(pos_count,neg_count,*,cfg=StableDSOptions()):
    p,n=np.broadcast_arrays(np.asarray(pos_count,dtype=np.float64),np.asarray(neg_count,dtype=np.float64))
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(n))):
        raise ValueError('counts must be finite, no NaN/Inf')
    if np.any(p<0.) or np.any(n<0.):
        raise ValueError('counts cannot be negative')
    if cfg.n_eff_cap is not None:
        peak=np.maximum(p,n)
        scale=np.where(peak>cfg.n_eff_cap,cfg.n_eff_cap/np.maximum(peak,1.),1.)
        p,n=p*scale,n*scale
    a=p*np.log1p(-cfg.r_pos)
    b=n*np.log1p(-cfg.r_neg)
    shift=np.maximum(a,b)
    pa=np.exp(a-shift)
    pb=np.exp(b-shift)
    pu=np.exp(np.minimum(a,b))
    fp=-np.expm1(a);en=-np.expm1(b)
    K=fp*en
    mf_num=pb*fp;me_num=pa*en
    den=mf_num+me_num+pu
    if not np.all(np.isfinite(den)) or np.any(den<=0):
        raise FloatingPointError('unrepresentable DS denominator')
    yager=(np.zeros_like(K,dtype=bool) if cfg.yager_threshold is None else K>cfg.yager_threshold)
    up=np.exp(a);un=np.exp(b)
    mf=np.where(yager,fp*un,mf_num/den)
    me=np.where(yager,en*up,me_num/den)
    mu=np.where(yager,up*un+K,pu/den)
    stack=np.stack(np.broadcast_arrays(mf,me,mu),axis=-1).astype(np.float32)
    d=np.sum(stack,axis=-1,keepdims=True,dtype=np.float64)
    if not np.all(np.isfinite(d)) or np.any(d<=0.):
        raise FloatingPointError('nonfinite DS mass')
    stack=(stack/d).astype(np.float32)
    return stack[...,0],stack[...,1],stack[...,2],K.astype(np.float32),yager
