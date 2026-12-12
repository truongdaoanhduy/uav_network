"""CPU vs CUDA parity for isolated stochastic gain multiplier; no full mission.

Runtime E1024 sample is independent of this small per-link algebra parity check.
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import warp as wp
from scripts.audits.v271_sinr_shadow_multipath_gpu import (
    G0_1M,multiply_rooftop_gain_v271,symmetric_normals,
)


def apply(device,gain,pos,shadow,xi,xq,mode=(1,1)):
    shape=gain.shape
    ga=wp.array(gain.copy(),dtype=wp.float32,device=device)
    po=wp.array(pos,dtype=wp.float32,device=device)
    sh=wp.array(shadow,dtype=wp.float32,device=device)
    r=wp.array(xi,dtype=wp.float32,device=device)
    q=wp.array(xq,dtype=wp.float32,device=device)
    fail=wp.array(np.zeros((shape[0],),dtype=np.uint8),dtype=wp.uint8,device=device)
    wp.launch(multiply_rooftop_gain_v271,dim=shape,inputs=[ga,po,sh,r,q,fail,0,*mode],device=device)
    return ga.numpy()


def main():
    p=argparse.ArgumentParser();p.add_argument('--envs',type=int,default=64);a=p.parse_args()
    wp.init();rng=np.random.default_rng(44)
    E=a.envs
    pos=np.zeros((E,7,3),dtype=np.float32)
    pos[:,:,:2]=rng.uniform(25,975,size=(E,7,2))
    pos[:,:6,2]=50.
    gain=np.zeros((E,7,7),dtype=np.float32)
    for i in range(7):
        for j in range(7):
            if i==j:continue
            d=np.maximum(1.,np.linalg.norm(pos[:,i,:]-pos[:,j,:],axis=1))
            gain[:,i,j]=G0_1M/d**2
    # symmetric 10dB NLOS loss and 0dB LoS, plus explicit zero to mimic blackout
    for i in range(7):
        for j in range(i+1,7):
            if (i+j)%2==0:gain[:,i,j]*=.01;gain[:,j,i]*=.01
            if (i+j)%5==0:gain[:,i,j]=0;gain[:,j,i]=0
    sh=symmetric_normals(rng,E);r=symmetric_normals(rng,E);q=symmetric_normals(rng,E)
    out_cpu=apply('cpu',gain,pos,sh,r,q)
    devices=wp.get_cuda_devices()
    if not devices:
        print('V271_PARITY_CPU_ONLY',E)
        return
    dev='cuda:0'
    out_cuda=apply(dev,gain,pos,sh,r,q)
    if not np.array_equal(out_cuda==0,out_cpu==0):raise AssertionError('blackout zeros changed')
    mask=gain>0
    rel=float(np.max(np.abs(out_cpu[mask]-out_cuda[mask])/np.maximum(out_cpu[mask],1e-30)))
    reciprocity=float(np.max(np.abs(out_cuda-out_cuda.transpose(0,2,1))))
    report=dict(envs=E,max_relative_error=rel,reciprocity_abs=reciprocity,
                zero_count=int((gain==0).sum()),positives=int(mask.sum()))
    print('V271_CPU_GPU_GAIN_PARITY',json.dumps(report),flush=True)
    if rel>2e-5:raise AssertionError('CPU/CUDA divergence >2e-5')
    if reciprocity>1e-12:raise AssertionError('channel not reciprocal')
    print('V271_GAIN_PARITY_PASS',flush=True)

if __name__=='__main__':main()
