#!/usr/bin/env python3
"""Paired geometry/FoV/DS pooling probe on actual V275/V276 CPU Warp worlds.

NOT learning, NOT a proof about neural policy performance. Geometry is consulted
only by the analyst/planner upper bound, never passed to the simulated actor.
"""
import argparse
from heapq import heappush, heappop
import json
from pathlib import Path
import sys
import numpy as np
import warp as wp

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import encode_actor_observation_v277

SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'


def rects_from_world(world,e):
    b=world.build_wp.numpy()
    n=world.params.num_buildings
    rows=b[e*n:(e+1)*n,:]
    assert rows.shape==(n,5) and np.all(rows[:,3]<0)
    return [(float(r[0]-r[2]),float(r[1]+r[3]),float(r[0]+r[2]),float(r[1]-r[3])) for r in rows]


def segment_box_intersect(start,end,box,margin=0.):
    # Liang-Barsky on [0,1] segment. 3D height fixed 110m exceeds UAV h50.
    x0,y0=start; x1,y1=end
    lo_x,lo_y,hi_x,hi_y=box
    lo_x-=margin; lo_y-=margin; hi_x+=margin; hi_y+=margin
    lo,hi=0.,1.
    for s,d,a,b in ((x0,x1-x0,lo_x,hi_x),(y0,y1-y0,lo_y,hi_y)):
        if abs(d)<1e-12:
            if s<a or s>b:return False
            continue
        t0,t1=(a-s)/d,(b-s)/d
        lo=max(lo,min(t0,t1));hi=min(hi,max(t0,t1))
        if lo>hi:return False
    return True


def a_star(start,dest,boxes,margin=7.):
    # Demonstrate navigation if an externally surveyed obstacle map is available.
    # Native 20x20 cells, 8-neighbor edges checked against exact rectangles.
    mid=lambda idx: ((idx%20+0.5)*50.,(idx//20+0.5)*50.)
    cid=lambda xy: int(np.clip(xy[1]//50,0,19))*20+int(np.clip(xy[0]//50,0,19))
    occupied=np.array([any((b[0]-margin<=mid(i)[0]<=b[2]+margin and b[1]-margin<=mid(i)[1]<=b[3]+margin) for b in boxes) for i in range(400)],dtype=bool)
    s=cid(start);t=cid(dest)
    if occupied[s] or occupied[t]:return None
    queue=[];heappush(queue,(0.,0.,s));distance={s:0.};parents={}
    h=lambda k:np.linalg.norm(np.subtract(mid(k),mid(t)))
    while queue:
        _,g,u=heappop(queue)
        if g>distance[u]+1e-5:continue
        if u==t:
            chain=[u]
            while u in parents:
                u=parents[u];chain.append(u)
            chain.reverse()
            pts=[start]+[mid(i) for i in chain]+[dest]
            length=sum(np.linalg.norm(np.subtract(pts[i+1],pts[i])) for i in range(len(pts)-1))
            return length,pts
        x,y=u%20,u//20
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                if dx==dy==0:continue
                nx,ny=x+dx,y+dy
                if not (0<=nx<20 and 0<=ny<20):continue
                v=ny*20+nx
                if occupied[v] or any(segment_box_intersect(mid(u),mid(v),b,margin) for b in boxes):continue
                ng=g+np.linalg.norm(np.subtract(mid(v),mid(u)))
                if ng+1e-5<distance.get(v,float('inf')):
                    distance[v]=ng;parents[v]=u;heappush(queue,(ng+h(v),ng,v))
    return None


def summarize(a):
    a=np.asarray(a,dtype=np.float64)
    return {'count':int(a.size),'mean':float(np.mean(a)) if len(a) else None,
            'median':float(np.median(a)) if len(a) else None,
            'min':float(np.min(a)) if len(a) else None,
            'max':float(np.max(a)) if len(a) else None}


def run(seed,envs,ticks):
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=envs,device='cpu',seed=seed)
    w=WarpParallelMissionV80(p)
    assert p.fov_radius_m==50 and p.pd==.9 and p.pf==.1
    pos=w.buffers['positions'].numpy()
    truth=w.buffers['truth'].numpy().reshape(envs,20,20)
    geom=[];direct=[];routes=[];hits=[];rect_share=[];merges=[];lost_loc=[];partial_build=[]
    for e in range(envs):
        boxes=rects_from_world(w,e)
        occupied=np.array([[any(b[0]<=50*x+25<=b[2] and b[1]<=50*y+25<=b[3] for b in boxes) for x in range(20)] for y in range(20)])
        rect_share.append(occupied.mean())
        partial_build.append(np.sum((occupied.reshape(10,2,10,2).sum(axis=(1,3))>0)&(occupied.reshape(10,2,10,2).sum(axis=(1,3))<4)))
        coarse_t=truth[e].reshape(10,2,10,2).sum(axis=(1,3))
        merges.append(int(np.count_nonzero(coarse_t>1)))
        # Target truth is uint8; cast before subtraction to prevent unsigned underflow.
        lost_loc.append(int(np.maximum(coarse_t.astype(np.int32)-1,0).sum()))
        start=tuple(map(float,pos[e,0,:2]));dest=(925.,925.)
        bhit=sum(segment_box_intersect(start,dest,b) for b in boxes)
        hits.append(bhit)
        direct.append(float(np.linalg.norm(np.subtract(dest,start))))
        plan=a_star(start,dest,boxes,margin=7.)
        routes.append(None if plan is None else float(plan[0]))
    observations=[]
    for tick in range(ticks):
        action=np.zeros((envs,6,2),np.float32)
        if tick>=1:
            # Same exploratory outbound policy for all map-input modes.
            action[:]=np.array([[.9,.9],[.9,.4],[.4,.9],[.8,0.],[0.,.8],[.8,.2]],np.float32)
        w.step(wp.array(action,dtype=wp.float32,device='cpu'),wp.zeros((envs,6),dtype=wp.int32,device='cpu'))
        if tick not in {0,4,ticks-1}:continue
        gen=w.network.data['ledger_gen'].numpy()
        obs=w.buffers['obs'].numpy()
        mask=w.buffers['mask'].numpy()
        known=(gen[:,:6,:,:]>=0).any(axis=2)
        if tick==0:
            own=np.stack([gen[:,u,u,:]>=0 for u in range(6)],axis=1)
            visible_first=own.sum(axis=2)
        blocks=known.reshape(envs,6,10,2,10,2).sum(axis=(3,5))
        touched=blocks>0
        partial=(blocks>0)&(blocks<4)
        full,lean=torch_like(obs,mask)
        assert full.shape==(envs,6,553) and lean.shape==(envs,6,353)
        observations.append({
            'tick':tick+1,'known_native_cells_per_uav':summarize(known.sum(axis=-1)),
            'partial_2x2_blocks_per_uav':summarize(partial.sum(axis=(2,3))),
            'touched_2x2_blocks_per_uav':summarize(touched.sum(axis=(2,3))),
            'partial_fraction_of_touched':float(np.sum(partial)/max(1,np.sum(touched))),
            'pooled_unknown_mean':float(obs[:,:,214:314].mean()),
            'gcs_evidence_cells_mean':float((gen[:,6]>=0).any(axis=1).sum(axis=1).mean()),
        })
    good=np.array([k for k in routes if k is not None]);direct_valid=np.array([direct[i] for i,r in enumerate(routes) if r is not None])
    return {'seed':seed,'envs':envs,'ticks':ticks,
        'FoV_cell_centers_per_uav_at_tick1':summarize(visible_first),
        'target_20x20_mapped_to_10x10':{'true_targets_per_env':int(p.num_targets),'multiple_targets_in_same_100m_block':summarize(merges),'target_cells_not_individually_identifiable_after_pooling':summarize(lost_loc)},
        'buildings':{'count_per_env':int(p.num_buildings),'occupied_native_50m_cell_fraction':summarize(rect_share),'mixed_obstacle_100m_blocks_per_env':summarize(partial_build)},
        'same_map_geometry_prior_upper_bound':{'goal_m':[925,925],'straight_paths_intersect_building_count':int(np.count_nonzero(hits)),'straight_paths_total':envs,'straight_intersections_per_path':summarize(hits),'Astar_found':int(len(good)),'Astar_not_found':int(envs-len(good)),'Astar_path_over_direct_ratio':summarize(good/direct_valid)},
        'observation_snapshots':observations}


def torch_like(obs,mask):
    import torch
    raw=torch.from_numpy(obs.copy());ms=torch.from_numpy(mask.copy())
    full=encode_actor_observation_v277(raw,ms,'full553')
    lean=encode_actor_observation_v277(raw,ms,'ds_lean353')
    return full,lean


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--envs',type=int,default=16);ap.add_argument('--ticks',type=int,default=16);ap.add_argument('--seed',type=int,default=44);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();wp.init();r=run(a.seed,a.envs,a.ticks);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
