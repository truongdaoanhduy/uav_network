#!/usr/bin/env python3
"""RTX3060 real CUDA deterministic act_batch() latency; not E2E throughput."""
from __future__ import annotations
import argparse,json,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from uav_network.algorithms.configuration.loader import load_learner_config
from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3,CanonicalContinuousMASAC
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3,IndependentBMMMASAC


def main():
 p=argparse.ArgumentParser();p.add_argument('--batch',type=int,default=1024);p.add_argument('--repeat',type=int,default=40);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 assert torch.cuda.is_available();torch.set_float32_matmul_precision('highest')
 cfg=load_learner_config(ROOT/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml');torch.manual_seed(101)
 obs=torch.randn(args.batch,6,553,device='cuda:0')*.01;obs[:,:,9]=1.
 rows=[]
 for name,classes in [('matd3',(CanonicalContinuousMATD3,IndependentBMMMATD3)),('masac',(CanonicalContinuousMASAC,IndependentBMMMASAC))]:
  ref,fast=[cls(cfg,553,3318,'cuda:0') for cls in classes]
  fast.actors.load_state_dict(ref.actors.state_dict())
  refdet=ref.act_batch(obs,deterministic=True,return_tensors=True).continuous
  fastdet=fast.act_batch(obs,deterministic=True,return_tensors=True).continuous
  diff=float((refdet-fastdet).abs().max())
  for label,model in [('canonical',ref),('bmm',fast)]:
   samples=[]
   for k in range(5+args.repeat):
    torch.cuda.synchronize();st=time.perf_counter()
    out=model.act_batch(obs,deterministic=True,return_tensors=True)
    torch.cuda.synchronize();ms=(time.perf_counter()-st)*1e3
    if k>=5:samples.append(ms)
    assert tuple(out.continuous.shape)==(args.batch,6,2)
   rows.append(dict(algorithm=name,variant=label,median_ms=round(statistics.median(samples),4),
                    p90_ms=round(sorted(samples)[int(.9*(len(samples)-1))],4),max_det_abs_difference=diff))
  del ref,fast
 j=dict(device=torch.cuda.get_device_name(),torch_version=torch.__version__,batch=args.batch,
        repeats=args.repeat,scope='CUDA deterministic actor forward only not Warp/replay/update/episode throughput',rows=rows)
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(j,indent=2)+'\n')
 print(json.dumps(j,indent=2))
if __name__=='__main__':main()
