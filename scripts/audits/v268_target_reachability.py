"""V268 scientific audit: grid-conservative 2D reachability at fixed altitude.

An OPTIMISTIC target oracle (knows target position); NOT MATD3 performance,
not a shortest continuous-space path proof, not network delivery validation.
No runtime or scenario mutations are performed.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from collections import deque
try:
    from scipy import ndimage  # Optional optimization; CI/minimal CPU installs use BFS below.
except ImportError:
    ndimage = None

GRID_N=99
GRID_X=10.0+np.arange(GRID_N)*10.0
GXX,GYY=np.meshgrid(GRID_X,GRID_X,indexing='xy')
CONNECT_4=np.array([[0,1,0],[1,1,1],[0,1,0]],dtype=int)


def free_grid(buildings, clearance_m:float):
    """Safe XY cell-center candidate map with rectangle inflation (metres)."""
    free=np.ones((GRID_N,GRID_N),dtype=bool)
    for bx,by,hx,negative_hy,*_ in buildings:
        assert negative_hy<0 and hx>0, 'V267 expects rectangle XY cuboids'
        free &= ~((np.abs(GXX-bx)<=hx+clearance_m)&(np.abs(GYY-by)<=-negative_hy+clearance_m))
    return free


def xy_to_grid(xy, free, radius_cells:int=8):
    """Return nearest free lattice point within radius_cells*10m, else None."""
    x,y=map(float,xy)
    ix=int(np.clip(np.round((x-10.)/10.),0,GRID_N-1))
    iy=int(np.clip(np.round((y-10.)/10.),0,GRID_N-1))
    for r in range(radius_cells+1):
        c=[]
        for j in range(max(0,iy-r),min(GRID_N,iy+r+1)):
            for i in range(max(0,ix-r),min(GRID_N,ix+r+1)):
                if free[j,i] and max(abs(j-iy),abs(i-ix))<=r:
                    c.append((j,i))
        if c:
            return min(c,key=lambda v:(GRID_X[v[1]]-x)**2+(GRID_X[v[0]]-y)**2)
    return None


def segment_hits_rect_xy(a,b,buildings):
    """Continuous 2D ray/slab intersection; at h=50m all 110m roofs block ray."""
    x0,y0=map(float,a);x1,y1=map(float,b)
    for cx,cy,hx,ny,*_ in buildings:
        lo=[cx-hx,cy+ny];hi=[cx+hx,cy-ny]
        tmin,tmax=0.,1.
        for v0,v1,l,h in ((x0,x1,lo[0],hi[0]),(y0,y1,lo[1],hi[1])):
            d=v1-v0
            if abs(d)<1e-12:
                if v0<l or v0>h:tmin,tmax=2.,1.;break
                continue
            t0,t1=(l-v0)/d,(h-v0)/d
            if t0>t1:t0,t1=t1,t0
            tmin=max(tmin,t0);tmax=min(tmax,t1)
            if tmin>tmax:break
        if tmin<=tmax:
            return True
    return False


def target_los_vantages(cid:int, free, buildings, fov_radius_m=50.):
    """All free 10m-lattice vantage points with cell-center FoV/continuous LOS."""
    tx=(cid%20+.5)*50.;ty=(cid//20+.5)*50.
    r=fov_radius_m-0.01
    j0=max(0,int(np.ceil((ty-r-10)/10)))
    j1=min(GRID_N-1,int(np.floor((ty+r-10)/10)))
    i0=max(0,int(np.ceil((tx-r-10)/10)))
    i1=min(GRID_N-1,int(np.floor((tx+r-10)/10)))
    found=[]
    for j in range(j0,j1+1):
        for i in range(i0,i1+1):
            if not free[j,i]:continue
            vx=GRID_X[i];vy=GRID_X[j]
            if (vx-tx)**2+(vy-ty)**2>r*r:continue
            if not segment_hits_rect_xy((vx,vy),(tx,ty),buildings):
                found.append((j,i))
    return found


def label_free_cells(free):
    """4-connected components; exact SciPy path or dependency-free BFS fallback."""
    if ndimage is not None:
        return ndimage.label(free,structure=CONNECT_4)
    lab=np.zeros(free.shape,dtype=np.int32)
    n=0
    for j in range(GRID_N):
        for i in range(GRID_N):
            if not free[j,i] or lab[j,i]!=0:
                continue
            n+=1
            q=deque(((j,i),))
            lab[j,i]=n
            while q:
                y,x=q.popleft()
                for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
                    yy,xx=y+dy,x+dx
                    if 0<=yy<GRID_N and 0<=xx<GRID_N and free[yy,xx] and lab[yy,xx]==0:
                        lab[yy,xx]=n
                        q.append((yy,xx))
    return lab,n


def audit_geometry(buildings,truth,starts,clearance_m:float):
    free=free_grid(buildings,clearance_m)
    labels,count=label_free_cells(free)
    sources=[xy_to_grid(xy,free) for xy in starts]
    source_labels={labels[s] for s in sources if s is not None and labels[s]>0}
    possible=0; no_view=0; disconnected=0;reachable=[];target_count=int(np.count_nonzero(truth))
    for cid in np.flatnonzero(truth):
        vantages=target_los_vantages(int(cid),free,buildings)
        if not vantages:
            no_view+=1;continue
        if any(labels[v] in source_labels for v in vantages):
            possible+=1;reachable.append(int(cid))
        else: disconnected+=1
    return dict(possible=possible,no_view=no_view,disconnected=disconnected,total=target_count,
                source_components=len(source_labels),free_fraction=float(free.mean()),reachable=reachable)


def run_scan(n,device,seed,config):
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(config,envs=n,device=device,seed=seed))
    builds=w.build_wp.numpy().reshape(n,20,5)
    truth=w.buffers['truth'].numpy()
    starts=w.buffers['positions'].numpy()[:,:6,:2]
    legal=w.buffers['target_legal_mask'].numpy()
    assert (truth.sum(1)==40).all()
    assert np.all(legal[truth.astype(bool)]==1)
    print('SCENE',dict(envs=n,seed=seed,device=device,buildings=20,roof_height_m=float(builds[0,0,4]),
                       targets_per_world=40,launch='6 UAV around GCS',alt_m=w.params.uav_alt_m),flush=True)
    records={}
    for margin in (2.,15.,25.):
        rows=[]
        for e in range(n):
            z=audit_geometry(builds[e],truth[e],starts[e],margin)
            rows.append(z)
        possible=np.array([x['possible'] for x in rows]);none=np.array([x['no_view'] for x in rows]);split=np.array([x['disconnected'] for x in rows])
        records[margin]=rows
        print('CLEARANCE',margin,'worlds',n,'reachable_targets',int(possible.sum()),'total_targets',int(40*n),
             'reachable_fraction',round(float(possible.mean()/40),6),'all40_worlds',int((possible==40).sum()),
             'no_view',int(none.sum()),'disconnected',int(split.sum()),
             'median_reachable',float(np.median(possible)),'p10',float(np.quantile(possible,.1)),
             'worst',int(possible.min()),'spawn_components_median',float(np.median([x['source_components'] for x in rows])),flush=True)
    return records


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--envs',type=int,default=128)
    ap.add_argument('--seed',type=int,default=44)
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--config',default='research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml')
    o=ap.parse_args()
    run_scan(o.envs,o.device,o.seed,o.config)
if __name__=='__main__':main()
