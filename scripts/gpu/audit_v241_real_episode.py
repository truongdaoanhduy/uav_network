#!/usr/bin/env python3
"""Run V241 V80 full real PHY+MAC+sensing+DS+shield+reward episode on CPU/CUDA."""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import warp as wp
from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
ROOT=Path(__file__).resolve().parents[2]
YAML=ROOT/'research/zhang_xue/configs/scenario_v241_strict_nonoverlap.yaml'

def run(mode:str, seed:int=44, envs:int=1, cap:int=1000, device:str="cpu"):
    cfg=GPUWorldV80Params.from_yaml(YAML,envs=envs,device=device,seed=seed)
    w=WarpParallelMissionV80(cfg)
    initial={k:int(w.buffers[k].numpy()[0]) for k in ('episode_id','failed','geometry_error')}
    initial['targets']=int(w.buffers['truth'].numpy()[0].sum())
    init_pos=w.buffers['positions'].numpy().copy()
    pi=np.pi
    angles=np.linspace(0.2,pi/2-0.2,6,dtype=np.float32)
    direction=np.stack([np.cos(angles),np.sin(angles)],axis=1)
    reward_sum=np.zeros(envs,dtype=np.float64)
    nsteps=0
    max_safety=0
    events=[]
    t0=time.monotonic()
    terminal_count=0;truncated_count=0
    for t in range(cap):
        if mode=='stationary':
            actions=np.zeros((envs,6,2),np.float32)
        elif mode=='outward':
            actions=np.tile(direction,(envs,1,1)).astype(np.float32)*0.27
        elif mode=='sweep':
            direction2=direction.copy()
            direction2[:,0]*=(1 if t//150%2==0 else -1)
            direction2[:,1]*=(1 if t//200%2==0 else -1)
            actions=np.tile(direction2,(envs,1,1)).astype(np.float32)*0.35
        else:
            raise ValueError(mode)
        d=np.ones((envs,6),dtype=np.int32)
        w.step(wp.array(actions,dtype=wp.float32,device=device),wp.array(d,dtype=wp.int32,device=device))
        reward_sum+=w.buffers['reward'].numpy()
        nsteps=t+1
        if t in (0,9,49,99,199,499,999) or (w.buffers['done'].numpy().any()):
            failed=w.buffers['failed'].numpy()
            overflow=w.network.data['overflow'].numpy()
            value={
                'step':nsteps,'failed':failed.tolist(),'overflow':overflow.tolist(),
                'truncated':w.buffers['truncated'].numpy().tolist(),
                'terminated':w.buffers['terminated'].numpy().tolist(),
                'safety_reason':w.buffers['safety_reason'].numpy().tolist(),
                'termination_reason':w.buffers['termination_reason'].numpy().tolist(),
                'confirmed_gcs_targets':[int(x) for x in w.buffers['gcs_tp'].numpy().sum(axis=1)],
                'mean_battery_j':np.mean(w.buffers['battery'].numpy(),axis=1).tolist(),
                'mean_reward':float(w.buffers['reward'].numpy().mean()),
                'radio_stats':{name:w.network.data[name].numpy().tolist() for name in ('stats_gcs','stats_e2e','stats_drop')},
                'observations_finite':bool(np.isfinite(w.buffers['obs'].numpy()).all()),
                'mean_position_xy':np.mean(w.buffers['positions'].numpy()[:,:6,:2],axis=1).tolist(),
            }
            events.append(value)
            print('STEP',nsteps,'failure',value['failed'],'overflow',value['overflow'],
                  'confirmed',value['confirmed_gcs_targets'],'GCSrx',value['radio_stats']['stats_gcs'],
                  'terminated',value['terminated'],'truncated',value['truncated'],flush=True)
        if w.network.data['overflow'].numpy().any():
            break
        if w.buffers['failed'].numpy().any():
            break
        if w.buffers['done'].numpy().any():
            terminal_count=int(np.count_nonzero(w.buffers['terminated'].numpy()))
            truncated_count=int(np.count_nonzero(w.buffers['truncated'].numpy()))
            break
    result={
        'mode':mode,'seed':seed,'envs':envs,'device':device,'requested_max_steps':cap,
        'actual_steps':nsteps,'actual_env_transitions':nsteps*envs,
        'safety_failure_any':bool(w.buffers['failed'].numpy().any()),
        'overflow_any':bool(w.network.data['overflow'].numpy().any()),
        'terminal_count':terminal_count,'truncated_count':truncated_count,
        'reached_1000_steps':nsteps>=1000,
        'reward_total_per_world':reward_sum.tolist(),
        'elapsed_sec':round(time.monotonic()-t0,3),
        'initial_state':initial,'checkpoints':events,
        'note':'Real V241 Warp environment, scripted actions (not learned policy); full PHY+MAC+sense+DS+shield+reward+termination. Not a policy performance claim.'
    }
    return result

if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--mode',choices=['stationary','outward','sweep'],default='outward')
    pa.add_argument('--cap',type=int,default=1000)
    pa.add_argument('--seed',type=int,default=44)
    pa.add_argument('--envs',type=int,default=1)
    pa.add_argument('--device',default='cuda:0')
    pa.add_argument('--output',type=Path,required=True)
    a=pa.parse_args()
    r=run(a.mode,a.seed,a.envs,a.cap,a.device)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2))
    print('AUDIT_RESULT',a.output,r['actual_steps'],'failure',r['safety_failure_any'],'overflow',r['overflow_any'],'elapsed',r['elapsed_sec'],flush=True)
