"""Warn source classification must separate braking lookahead from collisions."""
import torch
import warp as wp
from pathlib import Path
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.belief.dempster_shafer import fuse_raw_provenance_counts
from scripts.audits.v282_warning_false_confirmation import classify_warning_sources

P=Path(__file__).resolve().parents[1]/'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'


def test_physical_collision_can_be_absent_but_braking_margin_warns():
    p=GPUWorldV80Params.from_yaml(P,envs=1,device='cpu',seed=44,emit_pooled_observation=False)
    w=WarpParallelMissionV80(p)
    old=wp.to_torch(w.buffers['positions']).clone()
    vel=wp.to_torch(w.buffers['v_safe'])
    for u,(x,y) in enumerate(((12,150),(300,150),(500,150),(700,150),(900,150),(250,850))):
        old[0,u,0]=x;old[0,u,1]=y;vel[0,u]=0.
    vel[0,0,0]=-4.
    sources=classify_warning_sources(w,old)
    assert sources.shape==(1,3)
    assert int(sources[0,0])>=1 # Boundary braking margin even if next x=8.
    # Pure geometry warning: all pair separation stays above safe distance.
    assert int(sources[0,2])==0


def test_empty_cell_two_positive_false_detections_can_exceed_threshold():
    # Same Dempster-Shafer parameters as V275: mf=me=0.8.
    import numpy as np
    counts_p=np.array([2,0,0,0,0,0],dtype='uint16')
    counts_n=np.zeros(6,dtype='uint16')
    generation=np.array([2,-1,-1,-1,-1,-1],dtype='int16')
    f,empty,unknown=fuse_raw_provenance_counts(counts_p,counts_n,generation,mf=.8,me=.8,mode='sum')
    assert f>0.9 and unknown<0.2
    assert abs(f-.96)<1e-5 and abs(unknown-.04)<1e-5
