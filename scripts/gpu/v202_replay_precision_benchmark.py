"""Isolated CUDA replay precision/memory/sample benchmark (NOT training E2E)."""
from __future__ import annotations
import argparse,json,time,statistics,sys
from pathlib import Path
if __package__ in (None,''):
 sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay,compact_bytes
from uav_network.algorithms.core.action_types import Action


def run(*,capacity,envs,batch,fmt,device,iterations):
 dev=torch.device(device)
 if dev.type!='cuda':raise ValueError('CUDA device required for GPU benchmark')
 torch.cuda.set_device(dev)
 torch.cuda.empty_cache()
 free,total=torch.cuda.mem_get_info(dev)
 predicted=compact_bytes(capacity,envs,553,obs_storage_dtype=fmt)
 if predicted+int(0.5*1024**3)>free:
  return {'capacity':capacity,'envs':envs,'batch':batch,'format':fmt,
          'status':'SKIP_INSUFFICIENT_GPU_VRAM','predicted_replay_GiB':predicted/2**30,
          'free_before_GiB':free/2**30}
 torch.manual_seed(44)
 torch.cuda.reset_peak_memory_stats(dev)
 start=time.perf_counter()
 r=CudaCompactReplay(capacity,(6,553),3318,device=device,envs=envs,
                     obs_storage_dtype=fmt)
 act=Action(torch.zeros(envs,6,2,device=dev),torch.zeros(envs,6,dtype=torch.int64,device=dev))
 obs=torch.randn(envs,6,553,device=dev,dtype=torch.float32)*0.01
 nobs=torch.randn_like(obs)*0.01
 # At least B filled rows; sparse ref allocations remain < final_capacity.
 for i in range(max(3,(batch+envs-1)//envs)):
  nextobs=nobs.clone()
  r.add_batch(obs,obs.reshape(envs,-1),act,
              torch.ones(envs,device=dev),nextobs,nextobs.reshape(envs,-1),
              torch.zeros(envs,device=dev))
  obs,nobs=nobs,torch.randn_like(obs)*0.01
 assert len(r)>=batch
 torch.cuda.synchronize(dev)
 alloc=torch.cuda.memory_allocated(dev)
 # Trigger JIT/kernel warm-up outside timing.
 for _ in range(8):r.sample(batch,device)
 torch.cuda.synchronize(dev)
 times=[]
 for _ in range(iterations):
  torch.cuda.synchronize(dev)
  t=time.perf_counter()
  x=r.sample(batch,device)
  torch.cuda.synchronize(dev)
  times.append((time.perf_counter()-t)*1000)
 torch.cuda.synchronize(dev)
 return {'capacity':capacity,'envs':envs,'batch':batch,'format':fmt,'device':str(dev),
         'status':'BENCHMARK_COMPLETED','sample_median_ms':statistics.median(times),
         'sample_mean_ms':statistics.mean(times),'sample_p95_ms':sorted(times)[int(len(times)*.95)],
         'predicted_replay_GiB':predicted/2**30,'allocated_replay_GiB':r.allocated_bytes/2**30,
         'cuda_allocator_live_after_fill_GiB':alloc/2**30,
         'cuda_allocator_peak_GiB':torch.cuda.max_memory_allocated(dev)/2**30,
         'gpu_total_GiB':total/2**30,'gpu_free_before_GiB':free/2**30,
         'host_note':'Replay ONLY, no Warp world/learner; benchmark is not complete training'}


def main():
 p=argparse.ArgumentParser()
 p.add_argument('--capacity',type=int,default=262144)
 p.add_argument('--envs',type=int,default=256)
 p.add_argument('--batch',type=int,default=2048)
 p.add_argument('--fmt',choices=('fp16','fp32'),default='fp32')
 p.add_argument('--device',default='cuda:0')
 p.add_argument('--iterations',type=int,default=32)
 p.add_argument('--out',type=Path)
 a=p.parse_args()
 x=run(capacity=a.capacity,envs=a.envs,batch=a.batch,fmt=a.fmt,
       device=a.device,iterations=a.iterations)
 s=json.dumps(x,indent=2,ensure_ascii=False)+'\n'
 if a.out:
  a.out.parent.mkdir(parents=True,exist_ok=True)
  a.out.write_text(s)
 print(s)

if __name__=='__main__':main()
