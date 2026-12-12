#!/usr/bin/env python3
"""W=1/2/4 matched backlog/injection cadence GPU benchmark.

All windows have the same initial 400 source evidence cells per UAV, the same
route, same radio gain, seed, packet K and inject() opportunity every tick.
Only maximum unacknowledged application packets per destination differs.
No UAV mobility, sensing changes or adversarial no-network map is simulated.
"""
import argparse,json,time
import numpy as np
import torch,warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.layout_v67 import backing_bytes_per_environment_v67


def evaluate(*,envs=128,seed=44,k=62,steps=100,tick_us=1000):
    device='cuda:0' if wp.is_cuda_available() else 'cpu'
    out=[]
    for w in (1,2,4):
        n=WarpCompressedRadioNetworkV67(
            envs,num_uavs=6,grid_w=20,q_cap=64,k_entries=k,
            window_per_destination=w,seed=seed,
            cw_inclusive_upper=0,enable_peer=False,enable_data_mule=False,
            device=device)
        s=n.data
        g=np.full((envs,7,7),1e-8,dtype=np.float32)
        for i in range(7):g[:,i,i]=0
        n.set_channel_gain(g)
        routes=wp.to_torch(s['route_hop'])
        expires=wp.to_torch(s['route_expiry'])
        for i in range(6):
            routes[:,i,6]=6
            routes[:,6,i]=i
            expires[:,i,6]=20_000_000
            expires[:,6,i]=20_000_000
        versions=wp.to_torch(s['ledger_gen'])
        counts=wp.to_torch(s['ledger_pos'])
        for i in range(6):
            versions[:,i,i,:]=torch.arange(400,dtype=torch.int16,device=device)
            counts[:,i,i,:]=256
        dst=wp.array(np.full((envs,6),6,np.int32),dtype=wp.int32,device=device)
        checkpoints={min(steps,x) for x in (10,25,50,100,steps)}
        timeline=[]
        t0=time.perf_counter()
        for step in range(1,steps+1):
            # Same ONE injection opportunity per UAV per tick for every W.
            wp.launch(inject_v67,dim=(envs,6),inputs=[n.state,n.dims,dst],device=device)
            n.step(duration_us=tick_us,max_events=4096,check_host_guards=False)
            if step in checkpoints:
                if device.startswith('cuda'):torch.cuda.synchronize()
                sc=n.snapshot(('next_seq','stats_gcs','stats_e2e','stats_retry',
                               'stats_drop','overflow'))
                timeline.append(dict(t_us=step*tick_us,
                                     offered_seq=int(sc['next_seq'].sum()),
                                     delivered_data=int(sc['stats_gcs'].sum()),
                                     acked_e2e=int(sc['stats_e2e'].sum()),
                                     retries=int(sc['stats_retry'].sum()),
                                     drops=int(sc['stats_drop'].sum()),
                                     overflow_worlds=int(np.count_nonzero(sc['overflow']))))
        if device.startswith('cuda'):torch.cuda.synchronize()
        sim_s=time.perf_counter()-t0
        final_gcs=wp.to_torch(s['ledger_gen'])[:,6,:6,:]
        received=int((final_gcs>=0).sum().item())
        record=dict(w=w,envs=envs,seed=seed,device=device,k=k,
                    tick_us=tick_us,steps=steps,per_uav_dirty_initial=400,
                    total_initial_evidence=envs*6*400,
                    received_origin_cell_pairs=received,
                    pending_active=int(s['pending_valid'].numpy().sum()),
                    elapsed_wall_s=round(sim_s,4),
                    network_buffer_mib=round(
                        backing_bytes_per_environment_v67(
                            6,20,q_cap=64,k_entries=k,pending_window=w)*envs/1024**2,3),
                    timeline=timeline)
        print(json.dumps(record),flush=True)
        out.append(record)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--envs',type=int,default=128)
    ap.add_argument('--seed',type=int,default=44)
    ap.add_argument('--steps',type=int,default=100)
    ap.add_argument('--tick-us',type=int,default=1000)
    ap.add_argument('--k',type=int,choices=(16,32,62),default=62)
    ap.add_argument('--output')
    a=ap.parse_args()
    result=evaluate(envs=a.envs,seed=a.seed,steps=a.steps,tick_us=a.tick_us,k=a.k)
    if a.output:
        with open(a.output,'w') as f:json.dump({'rows':result},f,indent=2)
