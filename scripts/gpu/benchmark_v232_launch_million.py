#!/usr/bin/env python3
""">=1,000,001 true launch samples, vectorized independent episodes, no shortcuts.

Vectorized NumPy version of the direct XY uniform-square rejection sampler
in random_scene_v230.sample_launch_sector and Warp.reset_random_scene_v230.
Each sample consists of six individually drawn and vetted UAV coordinates.
Checks the FINAL accepted samples, not only candidate distributions.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np


def benchmark(samples: int=1_048_576, batch_size: int=32768, seed: int=44):
    rng=np.random.default_rng(seed)
    n_errors=0; n_failures=0
    rejected_pair=0; rejected_border=0; rejected_outside=0
    count_tries=0; max_proposals_per_uav=0
    min_dist=float('inf'); max_radius=0.0; min_wall=float('inf')
    batches=0; start=time.monotonic()
    for off in range(0,samples,batch_size):
        n=min(batch_size,samples-off)
        placed=np.empty((n,6,2),dtype=np.float32)
        for u in range(6):
            pending=np.arange(n,dtype=np.int32)
            local_tries=np.zeros(n,dtype=np.int32)
            for t in range(4096):
                if pending.size==0:
                    break
                local_tries[pending]+=1
                xx=200.0*rng.random(pending.size)
                yy=200.0*rng.random(pending.size)
                c=np.stack([xx,yy],axis=1).astype(np.float32)
                out_of_circle=(c[:,0].astype(np.float64)**2+c[:,1].astype(np.float64)**2>200.0**2)
                wall=(c[:,0]<10.0)|(c[:,1]<10.0)|(c[:,0]>990.0)|(c[:,1]>990.0)
                rejected_border+=int((~out_of_circle & wall).sum())
                if u:
                    # Evaluate pair safety in quantized float32 geometry but
                    # calculate distances in float64 for robust boundary verdict.
                    deltas=c.astype(np.float64)[:,None,:]-placed[pending,:u,:].astype(np.float64)
                    unsafe=(np.sum(deltas**2,axis=2)<=2500.0).any(axis=1)
                else:
                    unsafe=np.zeros(pending.size,dtype=bool)
                rejected_pair+=int((~wall & ~out_of_circle & unsafe).sum())
                rejected_outside+=int(out_of_circle.sum())
                accept=~wall & ~unsafe & ~out_of_circle
                placed[pending[accept],u,:]=c[accept]
                pending=pending[~accept]
            if pending.size:
                n_failures+=int(pending.size)
                n_errors+=int(pending.size)
                # Impossible in successful setup; do not validate uninitialized rows.
                raise AssertionError(f'{len(pending)} worlds could not fit all UAVs, u={u}')
            count_tries+=int(local_tries.sum())
            max_proposals_per_uav=max(max_proposals_per_uav,int(local_tries.max()))
        pairs=np.stack([np.linalg.norm(placed[:,i,:].astype(np.float64)-placed[:,j,:].astype(np.float64),axis=1)
                        for i in range(6) for j in range(i)],axis=1)
        min_dist=min(min_dist,float(pairs.min()))
        radii=np.linalg.norm(placed.astype(np.float64),axis=2)
        max_radius=max(max_radius,float(radii.max()))
        min_wall=min(min_wall,float(placed.min()))
        bad=np.any(pairs<=50.0,axis=1)|np.any(radii>200.00002,axis=1)|np.any(placed<10.0,axis=(1,2))
        if np.any(bad):
            n_errors+=int(bad.sum())
        batches+=1
    duration=time.monotonic()-start
    return dict(sampled_episodes=samples,seed=seed,n_uavs=6,gcs_xy=[0,0],
                launch_shape='90_degree_quarter_disk_direct_xy',radius_m=200.0,min_pair_separation_m=50.0,
                min_wall_margin_m=10.0,accepted_uav_positions=samples*6,
                accepted_pairwise_comparisons=samples*15,
                collision_or_boundary_violations=n_errors,placement_failures=n_failures,
                proposals_total=count_tries,rejected_close_uav_proposals=rejected_pair,
                rejected_wall_proposals=rejected_border,
                rejected_outside_circle_proposals=rejected_outside,
                max_proposals_for_one_uav=max_proposals_per_uav,
                minimum_accepted_pair_distance_m=min_dist,
                maximum_accepted_gcs_horizontal_distance_m=max_radius,
                minimum_accepted_wall_coordinate_m=min_wall,
                batches=batches,elapsed_s=round(duration,3),
                notes='vectorized realization of same six-UAV rejection-sampling rules; not 1M complete Warp PHY episodes or a proof for all seeds')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--samples',type=int,default=1_048_576)
    ap.add_argument('--batch-size',type=int,default=32768)
    ap.add_argument('--seed',type=int,default=44)
    ap.add_argument('--output',type=Path,default=Path('docs/v232_gcs_launch/launch_1048576_montecarlo.json'))
    args=ap.parse_args()
    if args.samples<1_000_001 or args.batch_size<=0:
        raise ValueError('Expected >= 1,000,001 independent episodes and positive batch-size')
    out=benchmark(args.samples,args.batch_size,args.seed)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
    if out['collision_or_boundary_violations'] or out['placement_failures']:
        raise SystemExit(2)
