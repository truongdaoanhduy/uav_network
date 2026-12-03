#!/usr/bin/env python3
"""V240 Warp CPU multi-seed/multi-world/multi-episode geometry integrity audit."""
from __future__ import annotations
import json,time,hashlib,argparse
from pathlib import Path
import numpy as np
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
ROOT=Path(__file__).resolve().parents[2]
YAML=ROOT/'research/zhang_xue/configs/scenario_v240_final_scene_e2e_audit.yaml'

def run(seeds=(44,45,46,47,48),envs=1024,resets=3):
    t0=time.monotonic(); failures={k:0 for k in ('geometry_error','failed','truth_count','uav_spawn','uav_pair_distance','building_size','building_launch_overlap','blackout_radius','blackout_overlap','blackout_gcs_overlap','illegal_target')}
    max_launch=0.0; min_uav_pair=1e9;min_blackout_gap=1e9;min_target_radius=1e9
    ids=set();collision=0;total=0
    cx=(np.arange(400)%20+.5)*50.;cy=(np.arange(400)//20+.5)*50.;r2=cx**2+cy**2
    for seed in seeds:
        w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(YAML,envs=envs,device='cpu',seed=seed))
        for i in range(resets+1):
            if i:w.reset()
            total+=envs
            failed=w.buffers['failed'].numpy();geom=w.buffers['geometry_error'].numpy()
            failures['failed']+=int((failed!=0).sum());failures['geometry_error']+=int((geom!=0).sum())
            truth=w.buffers['truth'].numpy();legal=w.buffers['target_legal_mask'].numpy();pos=w.buffers['positions'].numpy()[:,:6,:2].astype('float64')
            b=w.build_wp.numpy().reshape(envs,15,4).astype('float64');bo=w.blackout_wp.numpy().reshape(envs,7,3).astype('int32')
            failures['truth_count']+=int((truth.sum(1)!=30).sum())
            failures['illegal_target']+=int(np.any((truth==1)&((legal==0)|(r2[None,:]<201.**2)),axis=1).sum())
            min_target_radius=min(min_target_radius,float(np.where(truth>0,np.sqrt(r2)[None,:],np.inf).min()))
            r=np.linalg.norm(pos,axis=2);max_launch=max(max_launch,float(r.max()))
            failures['uav_spawn']+=int(((r>150.000001).any(axis=1)|(pos<10.).any(axis=(1,2))).sum())
            pair=np.stack([np.linalg.norm(pos[:,u]-pos[:,v],axis=1) for u in range(6) for v in range(u)],axis=1)
            min_uav_pair=min(min_uav_pair,float(pair.min()))
            failures['uav_pair_distance']+=int((pair<=50.).any(axis=1).sum())
            bw=b[:,:,2]*2.;bl=-b[:,:,3]*2.
            failures['building_size']+=int(np.any((bw<70)|(bw>120)|(bl<80)|(bl>140),axis=1).sum())
            bx0=np.maximum(b[:,:,0]-b[:,:,2],0.0)
            by0=np.maximum(b[:,:,1]+b[:,:,3],0.0)
            failures['building_launch_overlap']+=int(np.any(bx0*bx0+by0*by0 < (160.-1.e-4)**2,axis=1).sum())
            rad=bo[:,:,2]
            failures['blackout_radius']+=int(np.any((rad<100)|(rad>140),axis=1).sum())
            xy=(bo[:,:,:2]+.5)*50.
            gap=np.stack([np.linalg.norm(xy[:,u]-xy[:,v],axis=1)-rad[:,u]-rad[:,v] for u in range(7) for v in range(u)],axis=1)
            min_blackout_gap=min(min_blackout_gap,float(gap.min()))
            failures['blackout_overlap']+=int((gap<-.00001).any(axis=1).sum())
            failures['blackout_gcs_overlap']+=int(np.any(np.linalg.norm(xy,axis=2)<rad+155.,axis=1).sum())
            for row in pos.astype('float32'):
                tag=hashlib.blake2b(row.tobytes(),digest_size=16).digest()
                if tag in ids:collision+=1
                else:ids.add(tag)
            # Record *all* exact launched UAV positions by seed/world/episode.
    result={'seeds':list(seeds),'envs_per_seed':envs,'resets_after_init':resets,
            'actual_scene_resets':total,'zero_error_contract':all(v==0 for v in failures.values()),
            'violations':failures,'max_launch_radius_m':max_launch,
            'min_uav_pair_m':min_uav_pair,'min_blackout_pair_gap_m':min_blackout_gap,
            'duplicate_full_uav_launch_layouts':collision,'required_target_exclusion_m':201.0,'observed_min_target_distance_m':min_target_radius,
            'elapsed_sec':round(time.monotonic()-t0,3),
            'scope':'Actual Warp CPU world resets; not GPU verification, not episode transitions.'}
    if not result['zero_error_contract'] or collision:
        raise AssertionError(json.dumps(result))
    return result

if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--envs',type=int,default=1024)
    pa.add_argument('--resets',type=int,default=3)
    pa.add_argument('--output',type=Path,default=ROOT/'docs/v240_full_scenario_audit/warp_cpu_multiseed_resets.json')
    args=pa.parse_args()
    result=run(envs=args.envs,resets=args.resets)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
