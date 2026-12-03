#!/usr/bin/env python3
"""Stress actual Warp CPU V232 random scene kernel over >1M independent world/episode ids.

Each reset generates 6 UAV coordinates, 10 buildings and 5 blackout regions.
No algorithm/PHY training is run. Exits non-zero if any geometry sample is bad.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import warp as wp
from zhang_xue.gpu.kernels.random_scene_v230 import reset_random_scene_v230


def run(count=1_048_576,chunk=1024,seed=44):
    done=wp.array(np.ones(chunk,dtype=np.uint8),dtype=wp.uint8,device='cpu')
    ep=wp.zeros(chunk,dtype=wp.int32,device='cpu')
    buildings=wp.zeros((chunk*10,4),dtype=wp.float32,device='cpu')
    blackout=wp.zeros((chunk*5,3),dtype=wp.int32,device='cpu')
    spawn=wp.zeros((chunk,6,2),dtype=wp.float32,device='cpu')
    errors=wp.zeros(chunk,dtype=wp.uint8,device='cpu')
    all_layouts=np.empty((count,12),dtype=np.float32)  # 48 MiB for 1,048,576 resets
    nbad=0; nfails=0; maxr=0.0; minpair=float('inf'); minwall=float('inf');
    bbad=0; bobad=0; batches=0
    t0=time.monotonic()
    for start in range(0,count,chunk):
        n=min(count-start,chunk)
        if n<chunk:
            raise ValueError('Count must be a multiple of chunk size, for exact runtime accounting')
        episode=start//chunk
        wp.copy(ep,wp.array(np.full(chunk,episode,dtype=np.int32),dtype=wp.int32,device='cpu'))
        wp.launch(reset_random_scene_v230,dim=chunk,inputs=[
            done,ep,buildings,blackout,spawn,errors,10,5,seed,1,1,1,200.0,0,60,110,0],device='cpu')
        er=errors.numpy()
        nfails+=int(np.count_nonzero(er))
        if np.any(er):
            raise AssertionError(f'Warp geometry generation failed at episode={episode}, error codes {np.unique(er,return_counts=True)}')
        launch_f32=spawn.numpy()
        all_layouts[start:start+chunk]=launch_f32.reshape(chunk,12)
        s=launch_f32.astype(np.float64)
        b=buildings.numpy().reshape(chunk,10,4).astype(np.float64)
        bo=blackout.numpy().reshape(chunk,5,3).astype(np.int32)
        pair=np.stack([np.linalg.norm(s[:,i]-s[:,j],axis=1) for i in range(6) for j in range(i)],axis=1)
        r=np.linalg.norm(s,axis=2)
        minpair=min(minpair,float(pair.min()));maxr=max(maxr,float(r.max()));minwall=min(minwall,float(s.min()))
        nbad+=int(np.count_nonzero((pair<=50.0).any(axis=1)|(r>200.00002).any(axis=1)|(s<10).any(axis=(1,2))))
        dx=s[:,None,:,0]-b[:,:,None,0];dy=s[:,None,:,1]-b[:,:,None,1]
        bbad+=int(np.count_nonzero((dx*dx+dy*dy<=(b[:,:,None,2]+70.0-0.0001)**2).any(axis=(1,2))))
        dx=s[:,None,:,0]-(bo[:,:,None,0]+.5)*50;dy=s[:,None,:,1]-(bo[:,:,None,1]+.5)*50
        bobad+=int(np.count_nonzero((dx*dx+dy*dy<=(bo[:,:,None,2]*50.0)**2).any(axis=(1,2))))
        batches+=1
    raw=np.ascontiguousarray(all_layouts).view(np.dtype('V48')).ravel()
    unique_keys,inv,counts=np.unique(raw,return_inverse=True,return_counts=True)
    unique_count=len(unique_keys)
    repeated_layouts=count-int(unique_count)
    duplicate_pairs=[]
    for class_id in np.flatnonzero(counts>1)[:12]:
        ids=np.flatnonzero(inv==class_id).tolist()
        duplicate_pairs.append(ids)
    result=dict(sampled_warp_cpu_scene_resets=count,seed=seed,per_world_uavs=6,buildings=10,blackouts=5,
                repeated_full_six_uav_layouts=repeated_layouts,
                repeated_layout_examples=duplicate_pairs,
                world_gcs_xy=[0,0],launch_radius_m=200,min_pair_separation_m=50,wall_margin_m=10,
                bad_spawns=nbad,unplaceable_scene_worlds=nfails,buildings_overlapping_spawn=bbad,
                blackouts_covering_spawn=bobad,min_accepted_pair_m=minpair,max_radius_m=maxr,
                minimum_wall_coordinate_m=minwall,batches=batches,elapsed_s=round(time.monotonic()-t0,3),
                notes='Actual Warp CPU scene-generation kernel: no full mission reset/PHY and no CUDA execution')
    return result


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--count',type=int,default=1_048_576);a.add_argument('--chunk',type=int,default=1024)
    a.add_argument('--output',type=Path,default=Path('docs/v232_gcs_launch/warp_cpu_scene_1048576_stress.json'))
    v=a.parse_args();s=run(v.count,v.chunk)
    v.output.parent.mkdir(exist_ok=True,parents=True);v.output.write_text(json.dumps(s,indent=2))
    print(json.dumps(s,indent=2))
    assert not any(s[k] for k in ('bad_spawns','unplaceable_scene_worlds','buildings_overlapping_spawn','blackouts_covering_spawn','repeated_full_six_uav_layouts'))
