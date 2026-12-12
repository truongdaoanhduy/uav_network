#!/usr/bin/env python3
"""Strict Track1 V394 gate: real CPU vs CUDA World, event+ACK parity.

No GPU? Emit DEFERRED_NO_CUDA and exit 3, never report parity PASS.
Only compares deterministic execution with the SAME settings and seed, not a
substitute for exhaustive radio-index permutations, microsecond traces or
1000-step/multi-seed stress. Run each GPU separately, never copy CUDA tensors
onto a different device implicitly.

  PYTHONPATH=.:src:research/zhang_xue/src python audit/track1/kaggle_2xt4_parity_gate_v395.py --device cuda:0 --expected-gpus 2 --json-out /tmp/parity.json
"""
from __future__ import annotations
import argparse,json,sys,traceback
from pathlib import Path
import numpy as np,torch,warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365

N_INT=('event_count','stats_retry','overflow','stats_mac_ack','stats_e2e',
       'source_listen_poll_due','source_direct_ack_phy_ok')
N_FLOAT=('tx_airtime',)

def experiment(device:str,*,steps:int=3,envs:int=2,seed:int=44):
    world=make_one_hop_world_v365(envs=envs,seed=seed,device=device,
        hello_frame_bytes=82,neighbor82_v377=True,learned_ack_power_v392=True)
    if str(world.device)!=device:raise RuntimeError('device mismatch')
    xy=wp.zeros((envs,6,2),dtype=wp.float32,device=device)
    destination=wp.full((envs,6),7,dtype=wp.int32,device=device)
    rf=torch.full((envs,6),0.1,dtype=torch.float32,device=device)
    out=[]
    for step in range(steps):
        world.set_ack_power_v392(rf)
        world.step_radio_power(xy,destination,rf,rf)
        wp.synchronize_device(device)
        frame={key:world.network.data[key].numpy().copy() for key in (*N_INT,*N_FLOAT)}
        frame['battery']=world.buffers['battery'].numpy().copy()
        frame['step']=step
        if np.any(frame['overflow']):raise RuntimeError(f'overflow at step {step}: {frame["overflow"]}')
        out.append(frame)
    return out

def parity(reference,candidate):
    assert len(reference)==len(candidate)
    summary={'checked_steps':len(reference),'integer_exact':list(N_INT),
             'float_tol':{'tx_airtime':0,'battery_atol':0.15,'battery_rtol':3e-5}}
    for cpu,gpu in zip(reference,candidate):
        assert cpu['step']==gpu['step']
        for name in N_INT:
            if not np.array_equal(cpu[name],gpu[name]):
                raise AssertionError(f'D4-02/D4-08 integer parity FAILED step={cpu["step"]} field={name}: cpu={cpu[name]!r} gpu={gpu[name]!r}')
        np.testing.assert_array_equal(cpu['tx_airtime'],gpu['tx_airtime'])
        np.testing.assert_allclose(cpu['battery'],gpu['battery'],rtol=3e-5,atol=.15)
    return summary

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--expected-gpus',type=int,default=1)
    ap.add_argument('--steps',type=int,default=3)
    ap.add_argument('--envs',type=int,default=2)
    ap.add_argument('--seed',type=int,default=44)
    ap.add_argument('--json-out',type=Path,default=None)
    a=ap.parse_args()
    result={'gate':'V394_TRACK1_D4_02_D4_08_D5_17','device':a.device,
            'seed':a.seed,'envs':a.envs,'steps':a.steps,
            'torch_cuda_available':torch.cuda.is_available(),
            'warp_cuda_available':wp.is_cuda_available(),
            'visible_cuda_devices':torch.cuda.device_count()}
    if a.device=='cpu':
        if a.expected_gpus>0:
            result.update(status='CPU_ONLY_NOT_PARITY',reason='CPU-only does not exercise CUDA')
            code=2
        else:
            try:
                experiment('cpu',steps=a.steps,envs=a.envs,seed=a.seed)
                result.update(status='CPU_SMOKE_PASS',gpu_parity_verified=False)
                code=0
            except Exception as e:
                result.update(status='FAIL',exception=repr(e),trace=traceback.format_exc());code=1
    elif not (torch.cuda.is_available() and wp.is_cuda_available() and
            torch.cuda.device_count()>=a.expected_gpus):
        result.update(status='DEFERRED_NO_CUDA',reason='NVIDIA driver/required GPU count absent',gpu_parity_verified=False)
        code=3
    else:
        try:
            if torch.device(a.device).index is not None and torch.device(a.device).index>=torch.cuda.device_count():
                raise RuntimeError('CUDA index is not available')
            cpu=experiment('cpu',steps=a.steps,envs=a.envs,seed=a.seed)
            gpu=experiment(a.device,steps=a.steps,envs=a.envs,seed=a.seed)
            result.update(status='PASS',gpu_parity_verified=True,**parity(cpu,gpu))
            code=0
        except Exception as e:
            result.update(status='FAIL',gpu_parity_verified=False,exception=repr(e),trace=traceback.format_exc());code=1
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        a.json_out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return code

if __name__=='__main__':sys.exit(main())
