"""V394 complete-episode GCS PDR measurement with a *traffic-free* TTL tail.

This is a CONTROLLED stationary RF protocol, not an RL evaluation or a new
reward. It prevents right-censored packets at cutoff without pretending PDR at
200 training steps is final. All UAVs remain active, flying hover for the
mission duration, so battery is charged by real world motion/radio kernels.
"""
from __future__ import annotations
from pathlib import Path
import argparse,json
import numpy as np
import torch,warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_action_units_v383 import resolve_torch_device_v395
from scripts.gpu.one_hop_metrics_v387 import (
    accumulate_neighbor82_completed_v387,neighbor82_snapshot_before_reset_v388)
from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381


def evaluate_terminal_pdr_v394(*,seed:int=44,envs:int=2,horizon:int=26,
                                 offer_steps:int=3,device:str='cpu')->dict:
    if (type(seed) is not int or type(envs) is not int or envs<1 or envs>1024
            or type(horizon) is not int or not 16<=horizon<=1000
            or type(offer_steps) is not int or not 0<=offer_steps<=horizon-12):
        raise ValueError('offer_steps must leave >=12 s of no new DATA before horizon')
    dev=resolve_torch_device_v395(device,'device')
    if dev.type=='cuda' and not wp.is_cuda_available():
        raise RuntimeError('CUDA PDR requires NVIDIA Warp driver')
    w=make_one_hop_world_v365(envs=envs,seed=seed,device=str(dev),horizon=horizon,
                               hello_frame_bytes=82,neighbor82_v377=True)
    xy=wp.zeros((envs,6,2),dtype=wp.float32,device=str(dev))
    dst_gcs=wp.full((envs,6),7,dtype=wp.int32,device=str(dev))
    dst_silent=wp.zeros((envs,6),dtype=wp.int32,device=str(dev))
    on=torch.full((envs,6),.1,dtype=torch.float32,device=dev)
    early_rows=None
    if offer_steps==0:
        early_rows=read_neighbor82_gcs_metrics_v381(w.network)['rows']
    overflow_any=torch.zeros((),dtype=torch.bool,device=dev)
    premature_done=torch.zeros((),dtype=torch.bool,device=dev)
    # No per-step .numpy()/CPU-host decision; a single offer-window snapshot
    # is scientifically necessary to report observed PDR at the cutoff.
    for t in range(horizon):
        w.step_radio_power(xy,dst_gcs if t<offer_steps else dst_silent,on,on)
        overflow_any |= wp.to_torch(w.network.data['overflow']).ne(0).any()
        if t+1==offer_steps:
            early_rows=read_neighbor82_gcs_metrics_v381(w.network)['rows']
        if t<horizon-1:
            premature_done |= wp.to_torch(w.buffers['done']).ne(0).any()
    # Only synchronize once for fail-closed status at the end of the rollout.
    status=torch.stack((overflow_any,premature_done)).cpu().tolist()
    if status[0]:raise RuntimeError('Invalid PDR: event/queue overflow')
    if status[1]:raise RuntimeError('Mission terminated before expected measurement horizon')
    done=w.buffers['done'].numpy().astype(bool)
    if not bool(done.all()):
        raise RuntimeError('World did not finish the required full episode')
    snap=neighbor82_snapshot_before_reset_v388(w.network,done)
    gcsm=snap['neighbor82_gcs_metrics']['rows']
    score=accumulate_neighbor82_completed_v387(w.network,done)
    production=snap['neighbor82_production_metrics']
    offered=sum(x['generated_to_gcs'] for x in gcsm)
    received=sum(x['delivered_to_gcs'] for x in gcsm)
    if score['generated_to_gcs']!=offered or score['delivered_to_gcs']!=received:
        raise RuntimeError('Terminal cohort mismatch between GCS snapshots and completed metrics')
    if production['completed_gcs_offered']!=offered or production['completed_gcs_received']!=received:
        raise RuntimeError('Terminal held-out world mask failed production PDR accounting')
    if offered>0 and score['matured_valid_pdr_percent_v393'] is None:
        raise RuntimeError('Traffic-free tail did not close all packet cohorts')
    ps=w.network.data['hello_power_setting'].numpy()[:,:6]
    pd=w.network.data['data_power_setting'].numpy()[:,:6]
    maxw=float(max(np.max(ps),np.max(pd),w.network.dims.ack_tx_power_w))
    if maxw>.100001:
        raise RuntimeError('Reference 0.1 W power unexpectedly exceeded')
    if early_rows is None:
        raise RuntimeError('No offer cutoff snapshot available')
    early_offer=sum(int(x['generated_to_gcs']) for x in early_rows)
    early_rx=sum(int(x['delivered_to_gcs']) for x in early_rows)
    cutoff=dict(offered=early_offer,received=early_rx,
        cutoff_pdr_percent=(100.*early_rx/early_offer if early_offer else None),
        invalid_worlds=sum(int(x['cohort_invalid']) for x in early_rows),
        unmatured_live_in_ring=sum(int(x['active_unmatured_cohorts_in_ring']) for x in early_rows),
        time_step=offer_steps)
    if early_offer!=offered or early_rx>received:
        raise RuntimeError('Offered DATA changed after traffic-free tail')
    return {
        'protocol':'V394_REAL_CPU_CONTROLLED_TERMINAL_PDR_TRAFFIC_FREE_TTL_TAIL',
        'scope':'full episode, stationary deterministic traffic; NOT held-out MATD3 policy',
        'seed':seed,'worlds':envs,'device':str(dev),'episode_horizon':horizon,'offered_steps':offer_steps,
        'silent_tail_steps':horizon-offer_steps,'episode_completed':True,
        'terminal_episodes':score['completed_episodes'],
        'gcs_offered':offered,'gcs_received':received,
        'gcs_delivery_fraction_at_cutoff':(received/offered if offered else None),
        'offer_window_cutoff':cutoff,
        'matured_valid_pdr_percent':score['matured_valid_pdr_percent_v393'],
        'cohort_invalid_count':score['invalid_episodes'],
        'completed_gcs_offered':production['completed_gcs_offered'],
        'completed_gcs_received':production['completed_gcs_received'],
        'total_hello_generated':score['hello_generated'],
        'radio_power_max_w':maxw,
        'per_world_cohorts':gcsm,
        'completed_pdr_stats':score,
        'production_pdr_stats':production,
        'cuda_parity_tested':False,'matd3_training_tested':False,
    }


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    for name,default in (('seed',44),('envs',2),('horizon',26),('offer-steps',3)):
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--device',default='cpu',help='cpu or cuda:0/cuda:1; GPU results require real driver')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    r=evaluate_terminal_pdr_v394(seed=a.seed,envs=a.envs,
                                 horizon=a.horizon,offer_steps=a.offer_steps,device=a.device)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists():raise ValueError('Refuse to overwrite existing PDR evidence')
    a.output.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:r[k] for k in ('seed','worlds','episode_horizon',
        'gcs_offered','gcs_received','matured_valid_pdr_percent','terminal_episodes')},indent=2))
if __name__=='__main__':main()
