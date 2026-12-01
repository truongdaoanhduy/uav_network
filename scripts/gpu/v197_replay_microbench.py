#!/usr/bin/env python3
"""Bounded GPU replay benchmark: V196 baseline vs experimental no-sync prototype.

Measures synchronized wall time across repeated batches, never extrapolates to full
training throughput. Intentionally fixed E1024 R131072 B2048 to fit 12GiB Vast.
"""
from __future__ import annotations
import argparse,json,statistics,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import torch
from types import SimpleNamespace
from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay
from scripts.gpu.v197_cuda_zero_sync_replay import CudaZeroSyncCompactReplay


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=None)
    a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
    E,R,B,D=1024,131072,2048,'cuda:0'
    obs=torch.zeros((E,6,553),device=D);obs[:,:,9]=1.
    nxt=obs.clone()
    act=SimpleNamespace(continuous=torch.zeros(E,6,2,device=D),destination=torch.zeros(E,6,device=D,dtype=torch.long))
    rew=torch.zeros(E,device=D);term=torch.zeros_like(rew)
    def add(rb):rb.add_batch(obs,obs.reshape(E,-1),act,rew,nxt,nxt.reshape(E,-1),term)
    results={}
    for name,cls in (('v196',CudaCompactReplay),('v197_zero_sync_experimental',CudaZeroSyncCompactReplay)):
        rb=cls(R,(6,553),3318,device=D,envs=E,final_capacity=65536)
        for _ in range(8):add(rb)
        for _ in range(8):rb.sample(B,target_device=D)
        sample=[];insert=[]
        for rep in range(3):
            torch.cuda.synchronize();before=time.perf_counter()
            for _ in range(100):rb.sample(B,target_device=D)
            torch.cuda.synchronize();sample.append((time.perf_counter()-before)*1000/100)
            torch.cuda.synchronize();before=time.perf_counter()
            for _ in range(80):add(rb)
            torch.cuda.synchronize();insert.append((time.perf_counter()-before)*1000/80)
        results[name]={'sample_ms_median':round(statistics.median(sample),4),
                       'add_ms_median':round(statistics.median(insert),4),
                       'memory_gib':round(rb.allocated_bytes/2**30,4),
                       'all_sample_ms':[round(x,4) for x in sample],
                       'all_add_ms':[round(x,4) for x in insert]}
        del rb;torch.cuda.empty_cache()
    output={'gpu':torch.cuda.get_device_name(0),'E':E,'replay_capacity':R,
            'batch_size':B,'repetitions':3,'sample_iterations':100,'add_iterations':80,
            'synchronized_wall_time':True,'results':results,
            'disclaimer':'Microbenchmark only: not environment or end-to-end training throughput'}
    print(json.dumps(output,indent=2))
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(output,indent=2)+'\n')

if __name__=='__main__':main()
