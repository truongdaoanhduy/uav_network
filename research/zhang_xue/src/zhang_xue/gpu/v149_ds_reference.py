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
    n_eff_cap:int=25
    yager_threshold:float|None=None
    def __post_init__(self):
        if not (0<self.r_pos<1 and 0<self.r_neg<1):raise ValueError('mass parameters')
        if not(1<=self.n_eff_cap<=50):raise ValueError('count cap')
        if self.yager_threshold is not None and not (0<self.yager_threshold<1):raise ValueError('Yager threshold')

def ds_counts_stable(pos_count,neg_count,*,cfg=StableDSOptions()):
    p=np.minimum(np.maximum(np.asarray(pos_count,dtype=np.float64),0),cfg.n_eff_cap)
    n=np.minimum(np.maximum(np.asarray(neg_count,dtype=np.float64),0),cfg.n_eff_cap)
    up=np.exp(p*np.log1p(-cfg.r_pos))
    un=np.exp(n*np.log1p(-cfg.r_neg))
    fp=1-up;en=1-un
    K=fp*en
    mf_num=fp*un;me_num=en*up;mu_num=up*un
    den=mf_num+me_num+mu_num  # NOT 1-K (float cancellation)
    if np.any(den<=0):raise FloatingPointError('unrepresentable DS denominator')
    yager=(np.zeros_like(K,dtype=bool) if cfg.yager_threshold is None
           else K>cfg.yager_threshold)
    mf=np.where(yager,mf_num,mf_num/den)
    me=np.where(yager,me_num,me_num/den)
    mu=np.where(yager,mu_num+K,mu_num/den)
    stack=np.stack(np.broadcast_arrays(mf,me,mu),axis=-1).astype(np.float32)
    d=np.sum(stack,axis=-1,keepdims=True,dtype=np.float64)
    if np.any(d==0):raise FloatingPointError('mass underflow')
    stack=(stack/d).astype(np.float32)
    return stack[...,0],stack[...,1],stack[...,2],K.astype(np.float32),yager
