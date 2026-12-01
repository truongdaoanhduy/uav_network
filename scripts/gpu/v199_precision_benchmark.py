#!/usr/bin/env python3
"""True RTX3060 CUDA learner UPDATE-only microbenchmark, not policy quality."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--batch',type=int,default=2048)
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--repeats',type=int,default=12)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    import torch
    from uav_network.algorithms.configuration.loader import load_learner_config
    from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3,CanonicalContinuousMASAC
    from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3,IndependentBMMMASAC
    if not torch.cuda.is_available():raise RuntimeError('A real CUDA GPU required')
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    cfg=load_learner_config(ROOT/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')
    torch.manual_seed(44)
    device='cuda:0';n=6;b=args.batch
    obs=torch.randn(b,n,553,device=device)*.1;obs[:,:,9]=1
    nobs=torch.randn(b,n,553,device=device)*.1;nobs[:,:,9]=1
    batch=dict(observation=obs,next_observation=nobs,state=obs.reshape(b,3318),next_state=nobs.reshape(b,3318),
               continuous=torch.tanh(torch.randn(b,n,2,device=device)),reward=torch.randn(b,device=device)*.1,
               terminated=torch.zeros(b,device=device))
    rows=[]
    for name,ref,fast in [('matd3',CanonicalContinuousMATD3,IndependentBMMMATD3),
                          ('masac',CanonicalContinuousMASAC,IndependentBMMMASAC)]:
        for mode in ('original_fp32','bmm_fp32','bmm_tf32','bmm_bf16'):
            torch.set_float32_matmul_precision('high' if mode=='bmm_tf32' else 'highest')
            torch.manual_seed(60)
            model=(ref if mode=='original_fp32' else fast)(cfg,553,3318,device)
            if mode=='bmm_bf16':model.enable_amp_bf16()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)
            times=[];losses=[]
            for k in range(args.warmup+args.repeats):
                torch.cuda.synchronize()
                start=time.perf_counter()
                m=model.update(batch)
                torch.cuda.synchronize()
                ms=(time.perf_counter()-start)*1000.
                if k>=args.warmup:times.append(ms)
                if not all(math.isfinite(float(v)) for v in m.values()):
                    raise RuntimeError(f'Nonfinite learner {name}/{mode} {m}')
                losses.append(m)
            rows.append(dict(algorithm=name,mode=mode,median_ms=round(statistics.median(times),3),
                             mean_ms=round(statistics.mean(times),3),
                             p90_ms=round(sorted(times)[int(.9*(len(times)-1))],3),
                             updates=args.warmup+args.repeats,
                             peak_allocated_MiB=round(torch.cuda.max_memory_allocated(0)/2**20,2),
                             critic_loss=round(float(losses[-1]['critic_loss']),5),
                             final_actor_loss=round(float(losses[-1].get('actor_loss',0)),5)))
            print('ROW',name,mode,rows[-1]['median_ms'],flush=True)
            del model
            torch.cuda.empty_cache()
    j=dict(hardware=torch.cuda.get_device_name(0),torch=torch.__version__,
           compute_capability=list(torch.cuda.get_device_capability(0)),
           batch=args.batch,warmup=args.warmup,repeats=args.repeats,
           scope='CUDA learner.update only, synthetic fixed replay batch, not env FPS or RL return',rows=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(j,indent=2)+'\n')
    print('SAVED',args.output)

if __name__=='__main__':main()
