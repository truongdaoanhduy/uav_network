#!/usr/bin/env python3
"""Paired native-Warp control: direct steering vs surveyed-building A* prior.

The A* policy is a privileged map-prior upper bound, NOT an RL actor and not
an assertion that the UAV actually senses all obstacle locations.  Both
policies use the same seed, scenario, 2D action, and 66-candidate shield.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import warp as wp
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'scripts/audits')]
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from v278_observation_geometry_probe import SCENARIO,rects_from_world,a_star,summarize

GOAL=(925.,925.)


def run(seed,envs,ticks):
    params=GPUWorldV80Params.from_yaml(SCENARIO,seed=seed,envs=envs,device='cpu')
    a=WarpParallelMissionV80(params);b=WarpParallelMissionV80(params)
    np.testing.assert_array_equal(a.buffers['positions'].numpy(),b.buffers['positions'].numpy())
    np.testing.assert_array_equal(a.buffers['truth'].numpy(),b.buffers['truth'].numpy())
    np.testing.assert_array_equal(a.build_wp.numpy(),b.build_wp.numpy())
    original=a.buffers['positions'].numpy()[:,:6,:2].copy()
    paths=[]
    for e in range(envs):
        plan=a_star(original[e,0,:],GOAL,rects_from_world(a,e),margin=7.)
        paths.append(None if plan is None else plan[1])
    valid=np.array([p is not None for p in paths],bool)
    indices=np.ones(envs,np.int32)
    totals=np.zeros((2,envs),np.float64);failed=np.zeros((2,envs),bool)
    for i in range(ticks):
        for k,w in enumerate((a,b)):
            p=w.buffers['positions'].numpy()
            ac=np.zeros((envs,6,2),np.float32)
            for e in range(envs):
                if not valid[e]:continue
                if k==0:
                    waypoint=np.asarray(GOAL)
                else:
                    route=paths[e]
                    while indices[e]<len(route)-1 and np.linalg.norm(p[e,0,:2]-route[indices[e]])<22.:
                        indices[e]+=1
                    waypoint=np.asarray(route[indices[e]],dtype=np.float32)
                delta=waypoint-p[e,0,:2]
                d=float(np.linalg.norm(delta))
                if d>5:
                    ac[e,0]=delta/max(d,1.0)
            w.step(wp.array(ac,dtype=wp.float32,device='cpu'),wp.zeros((envs,6),dtype=wp.int32,device='cpu'))
            totals[k]+=w.buffers['intervention'].numpy()
            failed[k]|=(w.buffers['failed'].numpy()!=0)
    result={}
    for k,w in enumerate((a,b)):
        end=w.buffers['positions'].numpy()[:,0,:2]
        before=np.linalg.norm(original[:,0,:]-GOAL,axis=1)
        after=np.linalg.norm(end-GOAL,axis=1)
        idx=valid & (~failed[k])
        result['direct' if k==0 else 'map_prior_Astar']={
            'n_valid_scenarios':int(np.sum(idx)),
            'final_distance_m':summarize(after[idx]),
            'progress_m':summarize((before-after)[idx]),
            'intervention_sum_all_uavs':summarize(totals[k,idx]),
            'reached_within_75m':int(np.sum(after[idx]<75.)),
            'simulation_failed_count':int(np.sum(failed[k]&valid)),
        }
    good=valid&(~failed[0])&(~failed[1]);end_direct=np.linalg.norm(a.buffers['positions'].numpy()[:,0,:2]-GOAL,axis=1);end_astar=np.linalg.norm(b.buffers['positions'].numpy()[:,0,:2]-GOAL,axis=1)
    result['paired']={'n':int(np.sum(good)),'Astar_minus_direct_final_distance_m':summarize((end_astar-end_direct)[good]),'Astar_strictly_closer_count':int(np.sum((end_astar<end_direct-1.)&good)),'direct_strictly_closer_count':int(np.sum((end_direct<end_astar-1.)&good)),'Astar_missing_paths':int(np.sum(~valid))}
    return {'seed':seed,'envs':envs,'ticks':ticks,'goal':GOAL,'assessment':'PRESURVEYED_BUILDING_MAP_UPPER_BOUND_NOT_RL',**result}

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--seed',type=int,default=44);pa.add_argument('--envs',type=int,default=8);pa.add_argument('--ticks',type=int,default=100);pa.add_argument('--output',type=Path,required=True)
    x=pa.parse_args();wp.init();out=run(x.seed,x.envs,x.ticks);x.output.parent.mkdir(parents=True,exist_ok=True);x.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
