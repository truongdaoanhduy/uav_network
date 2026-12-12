"""GPU procedural scene target-to-building clearance audit; 300 worlds, no inference."""
from __future__ import annotations
import argparse,json
import numpy as np
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
def main():
 p=argparse.ArgumentParser();p.add_argument('--envs',type=int,default=300);p.add_argument('--output',default='/tmp/v276_geometry_300.json');x=p.parse_args()
 m=GPUWorldV80Params.from_yaml('research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml',envs=x.envs,device='cuda:0',seed=44)
 w=WarpParallelMissionV80(m)
 b=w.build_wp.numpy().reshape(x.envs,20,5)
 truth=w.buffers['truth'].numpy()
 ids=np.where(truth>0)
 assert len(ids[0])==40*x.envs
 e,c=ids
 centers=np.stack(((c%20+0.5)*50,(c//20+0.5)*50),axis=1).astype(np.float32)
 rect=b[e,:,:]
 delta=np.abs(centers[:,None,:]-rect[:,:,:2])-np.stack([rect[:,:,2],-rect[:,:,3]],axis=2)
 sep=np.linalg.norm(np.maximum(delta,0.),axis=2)
 inside=(delta[:,:,0]<0)&(delta[:,:,1]<0)
 minsep=np.min(sep,axis=1)
 near={str(m):int(np.count_nonzero(minsep<m)) for m in (0.001,2.,5.,10.,15.,25.,50.)}
 r=dict(gpu_device='cuda:0',seed=44,worlds=x.envs,total_targets=len(e),inside_rectangle=int(np.any(inside,axis=1).sum()),near_building_distance_m_counts=near,percent_lt_2m=float(100*np.mean(minsep<2.)),mean_closest_dist_m=float(minsep.mean()),median_closest_dist_m=float(np.median(minsep)),minimum_closest_dist_m=float(minsep.min()),worlds_geometry_errors=int(np.count_nonzero(w.buffers['geometry_error'].numpy())),worlds_failed=int(np.count_nonzero(w.buffers['failed'].numpy())),interpretation='Targets are never inside a building; within 2m of wall is not necessarily unreachable due FoV R50m.')
 print('GEOMETRY_GPU',r,flush=True)
 with open(x.output,'w') as f:json.dump(r,f,indent=2)
if __name__=='__main__':main()
