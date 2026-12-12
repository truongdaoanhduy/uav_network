#!/usr/bin/env python3
"""Live CUDA Warp W=1/2/4 E2E backlog stress, no model training.

Controls are identical across windows: fixed channel, 6 UAV+GCS, own-origin
400 unacknowledged evidence cells, deterministic MAC seeds. Differences in
source offered load are CAUSED by changed pending window (intended ablation).
This is NOT the actual randomized map/PHY scene and NOT a mission result.
"""
import argparse,json,time
import numpy as np
import torch
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.layout_v67 import backing_bytes_per_environment_v67

def run(envs,w,seed=44,k=16,steps=1):
    device='cuda:0' if wp.is_cuda_available() else 'cpu'
    t0=time.perf_counter()
    net=WarpCompressedRadioNetworkV67(
        envs,num_uavs=6,grid_w=20,q_cap=64,k_entries=k,
        window_per_destination=w,device=device,seed=seed,
        cw_inclusive_upper=0,enable_data_mule=False)
    s=net.data
    n=7
    g=np.ones((envs,n,n),np.float32)*1.0e-8
    for d in range(n):
        g[:,d,d]=0.0
    net.set_channel_gain(g)
    routes=wp.to_torch(s['route_hop'])
    expiry=wp.to_torch(s['route_expiry'])
    for u in range(6):
        routes[:,u,6]=6
        routes[:,6,u]=u
        expiry[:,u,6]=20_000_000
        expiry[:,6,u]=20_000_000
    gen=wp.to_torch(s['ledger_gen'])
    pos=wp.to_torch(s['ledger_pos'])
    for u in range(6):
        gen[:,u,u,:]=torch.arange(400,device=device,dtype=torch.int16)
        pos[:,u,u,:]=256
    dest=wp.array(np.full((envs,6),6,dtype=np.int32),dtype=wp.int32,device=device)
    for i in range(w):
        wp.launch(inject_v67,dim=(envs,6),inputs=[net.state,net.dims,dest],device=device)
    if device.startswith('cuda'):torch.cuda.synchronize()
    init_s=time.perf_counter()-t0
    before=net.snapshot(('q_count','overflow'))
    offered=int(before['q_count'][:,:6].sum())
    tick_t0=time.perf_counter()
    for t in range(steps):
        net.step(duration_us=100_000,max_events=4096,check_host_guards=False)
    if device.startswith('cuda'):torch.cuda.synchronize()
    tick_s=time.perf_counter()-tick_t0
    snap=net.snapshot(('overflow','stats_gcs','stats_mac_ack','stats_e2e',
                        'stats_retry','stats_drop','stats_ttl','q_count',
                        'gcs_latest','event_count'))
    return dict(envs=envs,seed=seed,window=w,k=k,network_only=True,device=device,
                simulated_us=100000*steps,
                source_data_offered=offered,
                source_data_offered_per_env=offered/envs,
                gcs_data_unique=int(snap['stats_gcs'].sum()),
                mac_ack=int(snap['stats_mac_ack'].sum()),
                e2e_ack=int(snap['stats_e2e'].sum()),
                retry=int(snap['stats_retry'].sum()),drop=int(snap['stats_drop'].sum()),
                ttl_drops=int(snap['stats_ttl'].sum()),
                overflow_envs=int(np.count_nonzero(snap['overflow'])),
                total_events=int(snap['event_count'].sum()),
                gcs_cells_with_evidence=int((snap['gcs_latest']>=0).sum()),
                pending_active=int(s['pending_valid'].numpy().sum()),
                init_s=round(init_s,4),network_ticks_s=round(tick_s,4),
                buffer_mib=round(backing_bytes_per_environment_v67(6,20,q_cap=64,k_entries=k,pending_window=w)*envs/1024**2,3))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--k',type=int,choices=(16,32,62),default=16)
    ap.add_argument('--envs',type=int,default=128)
    ap.add_argument('--steps',type=int,default=1)
    ap.add_argument('--output',default=None)
    args=ap.parse_args()
    rows=[]
    for w in (1,2,4):
        row=run(args.envs,w,k=args.k,steps=args.steps)
        print(json.dumps(row),flush=True)
        rows.append(row)
    if args.output:
        with open(args.output,'w') as f:json.dump({'rows':rows},f,indent=2)
