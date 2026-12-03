#!/usr/bin/env python3
"""Exact V235 Warp CPU reset-kernel stress, 10 cuboids and 5 metric-radius circles."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import warp as wp
from zhang_xue.gpu.kernels.random_scene_v230 import reset_random_scene_v230


def run(count=65536, chunk=1024, seed=44):
    if count%chunk:raise ValueError('count must be multiple of chunk')
    dev='cpu'
    done=wp.array(np.ones(chunk,np.uint8),dtype=wp.uint8,device=dev)
    ep=wp.zeros(chunk,dtype=wp.int32,device=dev)
    buildings=wp.zeros((chunk*10,4),dtype=wp.float32,device=dev)
    blackouts=wp.zeros((chunk*5,3),dtype=wp.int32,device=dev)
    launches=wp.zeros((chunk,6,2),dtype=wp.float32,device=dev)
    errors=wp.zeros(chunk,dtype=wp.uint8,device=dev)
    bad_metric=0;bad_launch=0;bad_spawn_in_blackout=0;bad_spawn_in_building=0;bad_buildings=0
    radii_min=1e5;radii_max=0;all_rad=[];max_launch_radius=0;min_pair=1e5
    t0=time.monotonic()
    for start in range(0,count,chunk):
        episode=start//chunk
        wp.copy(ep,wp.array(np.full(chunk,episode,dtype=np.int32),dtype=wp.int32,device=dev))
        wp.launch(reset_random_scene_v230,dim=chunk,inputs=[
            done,ep,buildings,blackouts,launches,errors,10,5,seed,1,2,1,200.,1,60,110,0],device=dev)
        fail=errors.numpy()
        if np.any(fail):raise AssertionError(f'geometry generator failed at batch {episode}: {np.unique(fail,return_counts=True)}')
        b=buildings.numpy().reshape(chunk,10,4).astype(np.float64)
        z=blackouts.numpy().reshape(chunk,5,3)
        xy=launches.numpy().astype(np.float64)
        radius=z[:,:,2]
        all_rad.append(np.bincount(radius.reshape(-1),minlength=111)[60:111])
        radii_min=min(radii_min,int(radius.min()));radii_max=max(radii_max,int(radius.max()))
        bad_metric+=int(np.count_nonzero((radius<60)|(radius>110)))
        d=np.linalg.norm(xy,axis=2)
        max_launch_radius=max(max_launch_radius,float(d.max()))
        pair=np.stack([np.linalg.norm(xy[:,i,:]-xy[:,j,:],axis=1) for i in range(6) for j in range(i)],axis=1)
        min_pair=min(min_pair,float(pair.min()))
        bad_launch+=int(np.count_nonzero((d>200).any(axis=1)|(pair<=50).any(axis=1)|(xy<10).any(axis=(1,2))))
        dx=xy[:,None,:,0]-(z[:,:,None,0]+.5)*50
        dy=xy[:,None,:,1]-(z[:,:,None,1]+.5)*50
        bad_spawn_in_blackout+=int(np.count_nonzero(((dx*dx+dy*dy)<=radius[:,:,None]**2).any(axis=(1,2))))
        dx=np.maximum(abs(xy[:,None,:,0]-b[:,:,None,0])-b[:,:,None,2],0)
        dy=np.maximum(abs(xy[:,None,:,1]-b[:,:,None,1])+b[:,:,None,3],0)
        bad_spawn_in_building+=int(np.count_nonzero(((dx*dx+dy*dy)<(70.-1e-4)**2).any(axis=(1,2))))
        bad_buildings+=int(np.count_nonzero((b[:,:,3]>=0).any(axis=1)))
    counts=np.sum(np.stack(all_rad),axis=0)
    out=dict(sampled_warp_cpu_scene_resets=count,worlds_per_batch=chunk,seed=seed,
             n_buildings=10,obstacle_shape='rectangle',n_blackouts=5,
             blackout_shape='circle_m',requested_radius_range_m=[60,110],
             min_generated_blackout_radius_m=radii_min,max_generated_blackout_radius_m=radii_max,
             observed_both_boundaries=bool(counts[0] and counts[-1]),
             total_blackout_regions_sampled=int(counts.sum()),
             bad_metric_radii=bad_metric,invalid_launch_layouts=bad_launch,
             scenes_with_spawn_in_blackout=bad_spawn_in_blackout,
             scenes_with_spawn_in_building=bad_spawn_in_building,
             scenes_with_invalid_building_tags=bad_buildings,
             max_launch_radius_m=max_launch_radius,min_pair_distance_m=min_pair,
             elapsed_s=round(time.monotonic()-t0,3),
             note='Actual Warp CPU geometry generation only; NOT complete MATD3/MASAC training.')
    assert all(out[k]==0 for k in ('bad_metric_radii','invalid_launch_layouts','scenes_with_spawn_in_blackout',
                                  'scenes_with_spawn_in_building','scenes_with_invalid_building_tags'))
    assert out['observed_both_boundaries']
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=65536)
    parser.add_argument('--chunk',type=int,default=1024)
    parser.add_argument('--seed',type=int,default=44)
    parser.add_argument('--output',type=Path,default=Path('docs/v235_blackout_60_110m/warp_cpu_geometry_65536.json'))
    args=parser.parse_args()
    result=run(args.count,args.chunk,args.seed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
