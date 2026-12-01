from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch,time,statistics,json,gc
from uav_network.algorithms.configuration.loader import load_learner_config
from scripts.gpu.v196_batched_critics import SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC
from scripts.gpu.v196_fused_optimizer import enable_fused_adam

D='cuda:0';B=2048;C=ROOT / 'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml'
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print('HARDWARE',torch.cuda.get_device_name(0),'torch',torch.__version__,'bf16',torch.cuda.is_bf16_supported(),flush=True)
cfg=load_learner_config(C)
print('HIDDEN',cfg.matd3.hidden_sizes,cfg.masac.hidden_sizes,flush=True)
torch.manual_seed(44)
obs=torch.randn((B,6,553),device=D)*0.035
obs[:,:,9]=1
nobs=obs*.98
state=obs.reshape(B,-1)
nstate=nobs.reshape(B,-1)
action=torch.randn(B,6,2,device=D).tanh()
reward=torch.linspace(-2,2,B,device=D)
term=torch.zeros(B,device=D)
term[::19]=1
batch=dict(observation=obs,next_observation=nobs,state=state,next_state=nstate,continuous=action,reward=reward,terminated=term)
results=[]
for alg,Cls in [('matd3',SharedActorBatchedCriticMATD3),('masac',SharedActorBatchedCriticMASAC)]:
 for mode in ['fp32','bf16','fp16']:
  gc.collect();torch.cuda.empty_cache();torch.manual_seed(144)
  obj=Cls(load_learner_config(C),553,3318,D)
  enable_fused_adam(obj)
  if mode=='bf16': obj.enable_amp_bf16()
  if mode=='fp16': obj.enable_amp_fp16()
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
  times=[]; losses=[];scales=[];error=None
  try:
   for i in range(25):
    torch.cuda.synchronize(); t0=time.perf_counter()
    out=obj.update(batch)
    torch.cuda.synchronize(); elapsed_ms=1000*(time.perf_counter()-t0)
    if not all(__import__('math').isfinite(float(v)) for v in out.values()):
     raise FloatingPointError('nonfinite loss')
    if i>=5:
     times.append(elapsed_ms);losses.append(out['critic_loss'])
    if mode=='fp16':scales.append(float(obj._v196_grad_scaler.get_scale()))
  except (Exception) as e:error=repr(e)
  x=dict(algorithm=alg,mode=mode,steps=len(times)+5 if not error else len(times)+5,
    measured_updates=len(times),median_ms=round(statistics.median(times),3) if times else None,
    mean_ms=round(statistics.mean(times),3) if times else None,
    p90_ms=round(sorted(times)[int(.9*len(times))-1],3) if times else None,
    peak_torch_memory_mb=round(torch.cuda.max_memory_allocated()/2**20,1),
    last_critic_loss=round(float(losses[-1]),6) if losses else None,
    fp16_scale_min=min(scales) if scales else None,fp16_scale_max=max(scales) if scales else None,
    error=error)
  results.append(x);print('ROW',json.dumps(x),flush=True)
  del obj
print('RESULT',json.dumps(dict(results=results,hardware='NVIDIA GeForce RTX 3060',batch=B,notes='Synthetic fixed minibatch B2048; full V197 critic architecture; 5 warmup, 20 timed learner.update calls per mode; fused Adam all modes. Not policy quality.')))
