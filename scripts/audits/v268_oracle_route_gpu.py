"""Oracle (truth-aware) target inspection route audit, NOT a learned-policy benchmark.

A*, fixed 50m altitude, rectangular 110m roofs, 10m lattice, 15m clearance,
cell-center LoS, 6 UAV, 1s tick. Runs actual Warp V267 physics + network.
The controller observes ground truth ONLY to plan routes; policy performance
must never be inferred from these results.
"""
from __future__ import annotations
import argparse
import heapq
import json
import math
import os
from pathlib import Path
import numpy as np

N=99
COORD=10.+10.*np.arange(N)
DIRECTIONS=((1,0,10.),(-1,0,10.),(0,1,10.),(0,-1,10.),(1,1,14.1421356),(-1,1,14.1421356),(1,-1,14.1421356),(-1,-1,14.1421356))
SECTORS=np.array([[180,220],[480,220],[800,220],[180,700],[480,700],[800,700]],dtype=float)


def rect_segment_blocked(p,q,builds,margin=0.):
    x0,y0=float(p[0]),float(p[1]);x1,y1=float(q[0]),float(q[1])
    for cx,cy,hx,neg_hy,*_ in builds:
        lo_x=cx-hx-margin;hi_x=cx+hx+margin
        lo_y=cy+neg_hy-margin;hi_y=cy-neg_hy+margin
        a,b=0.,1.
        for v,d,l,h in ((x0,x1-x0,lo_x,hi_x),(y0,y1-y0,lo_y,hi_y)):
            if abs(d)<1e-9:
                if v<l or v>h:a,b=2.,1.;break
                continue
            p0=(l-v)/d;p1=(h-v)/d
            if p0>p1:p0,p1=p1,p0
            a=max(a,p0);b=min(b,p1)
            if a>b:break
        if a<=b:return True
    return False


def occupancy(builds,margin):
    x,y=np.meshgrid(COORD,COORD)
    free=np.ones((N,N),dtype=bool)
    for cx,cy,hx,neg_hy,*_ in builds:
        free &= ~((np.abs(x-cx)<=hx+margin)&(np.abs(y-cy)<=-neg_hy+margin))
    return free


def near_index(p,free,max_step=6):
    ix=int(np.clip(np.round((float(p[0])-10.)/10.),0,N-1))
    iy=int(np.clip(np.round((float(p[1])-10.)/10.),0,N-1))
    for r in range(max_step+1):
        pts=[(j,i) for j in range(max(0,iy-r),min(N,iy+r+1)) for i in range(max(0,ix-r),min(N,ix+r+1)) if free[j,i]]
        if pts:return min(pts,key=lambda z:(COORD[z[1]]-p[0])**2+(COORD[z[0]]-p[1])**2)
    return None


def coord(z): return np.array((COORD[z[1]],COORD[z[0]]),dtype=float)


def a_star(free,start,goal):
    if start==goal:return [start]
    q=[(0.,start)];previous={start:None};g={start:0.}
    gy,gx=goal
    def heuristic(z):
        dx=abs(z[1]-gx);dy=abs(z[0]-gy)
        return 10*(dx+dy)+(14.1421356237-20)*min(dx,dy)
    while q:
        _,v=heapq.heappop(q)
        if v==goal:
            out=[]
            while v is not None:out.append(v);v=previous[v]
            return out[::-1]
        j,i=v
        for dj,di,w in DIRECTIONS:
            y,x=j+dj,i+di
            if not (0<=x<N and 0<=y<N and free[y,x]):continue
            if dj and di and not(free[j,x] and free[y,i]):continue
            nb=(y,x);cost=g[v]+w
            if cost+1e-6 < g.get(nb,float('inf')):
                g[nb]=cost;previous[nb]=v
                heapq.heappush(q,(cost+heuristic(nb),nb))
    return None


def compress_path(indices,builds,margin,origin):
    pts=[np.asarray(origin,dtype=float)]
    for z in indices[1:]:pts.append(coord(z))
    if len(pts)==1:return []
    dest=[];k=0
    while k<len(pts)-1:
        best=k+1
        for m in range(len(pts)-1,k,-1):
            if not rect_segment_blocked(pts[k],pts[m],builds,margin):
                best=m;break
        dest.append(pts[best]);k=best
    return dest


def candidate_vantages(cid,free,builds,radius=42.):
    tx=(int(cid)%20+.5)*50.;ty=(int(cid)//20+.5)*50.
    ix=np.flatnonzero(abs(COORD-tx)<=radius)
    iy=np.flatnonzero(abs(COORD-ty)<=radius)
    out=[]
    for j in iy:
        for i in ix:
            if not free[j,i]:continue
            c=(COORD[i],COORD[j]);sq=(c[0]-tx)**2+(c[1]-ty)**2
            if sq>radius*radius:continue
            if not rect_segment_blocked(c,(tx,ty),builds,0.):out.append((sq,(int(j),int(i))))
    out.sort()
    return [x[1] for x in out]


def plan_single(builds,truth,starts,margin=15.,return_home=False):
    free=occupancy(builds,margin)
    targets=np.flatnonzero(truth)
    ids=np.asarray(targets,int)
    txy=np.column_stack(((ids%20+.5)*50.,(ids//20+.5)*50.))
    sector=np.argmin(((txy[:,None,:]-SECTORS[None,:,:])**2).sum(axis=2),axis=1)
    paths=[];planned_targets=[];unplanned=[];lengths=[]
    for u in range(6):
        home=np.asarray(starts[u],dtype=float)
        here=near_index(home,free)
        if here is None:
            paths.append([]);planned_targets.append([]);lengths.append(0.);unplanned.extend(ids[sector==u].tolist());continue
        remaining=list(ids[sector==u]);route=[];ordered=[];dist_total=0.
        cur=home.copy()
        while remaining:
            tgt=min(remaining,key=lambda cid:(cur[0]-(cid%20+.5)*50.)**2+(cur[1]-(cid//20+.5)*50.)**2)
            remaining.remove(tgt)
            vantage=candidate_vantages(tgt,free,builds)
            if not vantage:
                unplanned.append(int(tgt));continue
            # Near-target vantage with a short approach from current point.
            picks=sorted(vantage,key=lambda z:np.linalg.norm(coord(z)-cur)+0.4*np.linalg.norm(coord(z)-np.array([(tgt%20+.5)*50.,(tgt//20+.5)*50.])))
            best=None
            for dst in picks[:12]:
                if not rect_segment_blocked(cur,coord(dst),builds,margin):
                    way=[coord(dst)];best=dst;break
                ast=a_star(free,here,dst)
                if ast is not None:
                    way=compress_path(ast,builds,margin,cur)
                    if not way or np.linalg.norm(way[-1]-coord(dst))>1.:
                        way.append(coord(dst))
                    best=dst;break
            if best is None:
                unplanned.append(int(tgt));continue
            prev=cur
            for waypoint in way:
                dist_total+=float(np.linalg.norm(waypoint-prev));prev=waypoint
                route.append([float(waypoint[0]),float(waypoint[1]),0,int(tgt)])
            cur=coord(best);here=best
            route[-1][2]=10  # dwell 10s at target LoS vantage to accumulate probabilistic DS evidence
            ordered.append(int(tgt))
        if return_home and ordered:
            dst=near_index(home,free)
            if dst is not None:
                if not rect_segment_blocked(cur,home,builds,margin):
                    home_route=[home]
                else:
                    ast=a_star(free,here,dst)
                    home_route=compress_path(ast,builds,margin,cur) if ast else []
                    if home_route and not rect_segment_blocked(home_route[-1],home,builds,margin):
                        home_route.append(home)
                prev=cur
                for wp_home in home_route:
                    dist_total+=float(np.linalg.norm(wp_home-prev));prev=wp_home
                    route.append([float(wp_home[0]),float(wp_home[1]),0,-1])
                if home_route:route[-1][2]=1  # park at original safe launch spot near GCS
        paths.append(route);planned_targets.append(ordered);lengths.append(dist_total)
    return paths, planned_targets, unplanned, lengths


def run(n,seed,steps,config,device,speed,emit,return_home=False):
    import warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(config,envs=n,device=device,seed=seed))
    builds=w.build_wp.numpy().reshape(n,20,5)
    truths=w.buffers['truth'].numpy()
    spawns=w.buffers['positions'].numpy()[:,:6,:2]
    routes=[];assigned=[];skipped=[];lengths=[]
    for e in range(n):
        r,assigned_e,skipped_e,dists=plan_single(builds[e],truths[e],spawns[e],margin=15.,return_home=return_home)
        routes.append(r);assigned.append(assigned_e);skipped.append(skipped_e);lengths.append(dists)
    nr_planned=sum(sum(len(x) for x in one) for one in assigned)
    print('ORACLE_PLAN',{'envs':n,'targets':n*40,'return_home':return_home,'planned_targets':nr_planned,'planning_failures':sum(map(len,skipped)),
                         'route_length_mean_per_uav_m':round(float(np.mean(lengths)),1),'route_length_max_uav_m':round(float(np.max(lengths)),1),
                         'route_length_max_world_uav_m':round(float(np.max(np.sum(np.asarray(lengths),axis=1))),1)},flush=True)
    index=np.zeros((n,6),dtype=np.int32)
    dwell=np.zeros((n,6),dtype=np.int32)
    final_safety=np.zeros(n,dtype=np.int32)
    sums=[]
    de=np.ones((n,6),np.int32)
    d=wp.array(de,dtype=wp.int32,device=device)
    for tick in range(steps):
        pos=w.buffers['positions'].numpy()[:,:6,:2]
        action=np.zeros((n,6,2),dtype=np.float32)
        for e in range(n):
            for u in range(6):
                ri=routes[e][u]
                if index[e,u]>=len(ri):continue
                x,y,hold,tcid=ri[index[e,u]]
                v=np.array((x-pos[e,u,0],y-pos[e,u,1]),dtype=float)
                dist=float(np.linalg.norm(v))
                if dist<6.0:
                    if hold and dwell[e,u]<hold:
                        dwell[e,u]+=1
                        continue
                    index[e,u]+=1;dwell[e,u]=0
                    if index[e,u]>=len(ri):continue
                    x,y,hold,tcid=ri[index[e,u]]
                    v=np.array((x-pos[e,u,0],y-pos[e,u,1]),dtype=float)
                    dist=float(np.linalg.norm(v))
                if dist>1e-8:
                    sp=min(speed,dist*.7)
                    action[e,u]=(v/dist*sp/15.0).astype(np.float32)
        a=wp.array(action,dtype=wp.float32,device=device)
        w.step(a,d)
        failed=int(np.count_nonzero(w.buffers['failed'].numpy()))
        geo=int(np.count_nonzero(w.buffers['geometry_error'].numpy()))
        overflow=int(np.count_nonzero(w.network.data['overflow'].numpy()))
        if failed or geo or overflow:
            print('RUNTIME_ALERT',dict(tick=tick+1,failed=failed,geometry=geo,overflow=overflow),flush=True)
            if geo or overflow:break
        if (tick+1)%150==0 or tick==steps-1:
            gen=w.network.data['ledger_gen'].numpy()[:,:6,:6,:]
            # Own evidence only; target cell visited/sensed when own ledger contains an accepted sample.
            own=np.stack([gen[:,u,u,:] for u in range(6)],axis=1)
            seen=(np.any(own>=0,axis=1)&(truths!=0)).sum(axis=1)
            pos_cnt=w.network.data['ledger_pos'].numpy()
            neg_cnt=w.network.data['ledger_neg'].numpy()
            from zhang_xue.belief.dempster_shafer import counts_to_canonical_ds_stable
            local_conf=np.zeros(n,dtype=int);gcs_conf=np.zeros(n,dtype=int)
            local_pos=(np.stack([pos_cnt[:,u,u,:] for u in range(6)],axis=1).astype(np.int32)).sum(axis=1)
            local_neg=(np.stack([neg_cnt[:,u,u,:] for u in range(6)],axis=1).astype(np.int32)).sum(axis=1)
            gcs_pos=pos_cnt[:,6,:,:].astype(np.int32).sum(axis=1)
            gcs_neg=neg_cnt[:,6,:,:].astype(np.int32).sum(axis=1)
            gcs_gen=w.network.data['ledger_gen'].numpy()[:,6,:,:]
            gcs_seen=(np.any(gcs_gen>=0,axis=1)&(truths!=0)).sum(axis=1)
            for e in range(n):
                for cid in np.flatnonzero(truths[e]):
                    if local_pos[e,cid]+local_neg[e,cid]>0:
                        mt,_,mu=counts_to_canonical_ds_stable(int(local_pos[e,cid]),int(local_neg[e,cid]),.8,.8)
                        if mt>=.9 and mu<=.2:local_conf[e]+=1
                    if gcs_pos[e,cid]+gcs_neg[e,cid]>0:
                        mt,_,mu=counts_to_canonical_ds_stable(int(gcs_pos[e,cid]),int(gcs_neg[e,cid]),.8,.8)
                        if mt>=.9 and mu<=.2:gcs_conf[e]+=1
            tp=w.buffers['gcs_tp'].numpy().sum(axis=1)
            current_xyz=w.buffers['positions'].numpy()[:,:6,:2]
            distances_to_gcs=np.linalg.norm(current_xyz,axis=2)
            route_done=int(sum(index[e,u]>=len(routes[e][u]) for e in range(n) for u in range(6)))
            target_route_done=int(sum(index[e,u]>=len([q for q in routes[e][u] if q[3]>=0]) for e in range(n) for u in range(6)))
            row=dict(tick=tick+1,mean_target_cells_sensed=float(np.mean(seen)),mean_gcs_confirmed=float(np.mean(tp)),
                     all40_sensed_worlds=int((seen==40).sum()),all40_gcs_worlds=int((tp==40).sum()),
                     failed=failed,geometry=geo,overflow=overflow,route_done_agents=route_done,
                     mean_local_confirmable=float(local_conf.mean()),mean_gcs_confirmable=float(gcs_conf.mean()),
                     mean_gcs_evidence_seen=float(gcs_seen.mean()),mean_uav_distance_from_gcs_m=float(distances_to_gcs.mean()),
                     target_route_done_agents=target_route_done)
            print('ROUTE_PROGRESS',row,flush=True);sums.append(row)
        if np.all([[index[e,u]>=len(routes[e][u]) for u in range(6)] for e in range(n)]) and tick>120:
            print('ALL_ORACLE_ROUTES_COMPLETED',tick+1,flush=True)
            # don't auto-terminate: allow further radio delivery when UAVs hold position
    ggen=w.network.data['ledger_gen'].numpy()[:,:,:,:]
    final_own_gen=np.stack([ggen[:,u,u,:] for u in range(6)],axis=1)
    sampled_by_own=np.any(final_own_gen>=0,axis=1)
    missed=[[int(cid) for cid in np.flatnonzero(truths[e] & ~sampled_by_own[e])] for e in range(n)]
    unfinished=[]
    for e in range(n):
        for u in range(6):
            entries=routes[e][u]
            target_entries=sum(1 for entry in entries if entry[3]>=0)
            if index[e,u]<target_entries:
                goal=entries[index[e,u]]
                cur=w.buffers['positions'].numpy()[e,u,:2]
                unfinished.append({'world':e,'uav':u,'target_index':int(index[e,u]),
                                   'target_waypoints':target_entries,'next_target_cell':int(goal[3]),
                                   'distance_to_next_waypoint_m':round(float(np.linalg.norm(cur-goal[:2])),2),
                                   'current_xy':np.round(cur,2).tolist(),'next_xy':goal[:2],
                                   'remaining_battery_j':round(float(w.buffers['battery'].numpy()[e,u]),1)})
    print('ORACLE_UNOBSERVED_TARGETS',missed,flush=True)
    print('ORACLE_UNFINISHED_TARGET_ROUTES',unfinished,flush=True)
    out={'missed_targets_by_world':missed,'unfinished_target_routes':unfinished,
         'envs':n,'seed':seed,'steps':steps,'speed_mps':speed,'scenario':config,
         'return_home':return_home,'planned_targets':nr_planned,'planning_failures':sum(map(len,skipped)),
         'route_distance_m':lengths,'progress':sums,
         'final_route_done_agents':int(sum(index[e,u]>=len(routes[e][u]) for e in range(n) for u in range(6))),
         'truth_target_count':int(truths.sum()),
         'final_world_safety_reason_counts':np.bincount(w.buffers['safety_reason'].numpy().astype(int),minlength=256).nonzero()[0].tolist()}
    if emit:Path(emit).write_text(json.dumps(out,indent=2))
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--envs',type=int,default=8)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--speed',type=float,default=7.)
    p.add_argument('--config',default='research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml')
    p.add_argument('--output',default=None)
    p.add_argument('--return-home',action='store_true',help='After observing assigned targets, fly back to original spawn for GCS delivery')
    a=p.parse_args();run(a.envs,a.seed,a.steps,a.config,a.device,a.speed,a.output,return_home=a.return_home)
if __name__=='__main__':main()
