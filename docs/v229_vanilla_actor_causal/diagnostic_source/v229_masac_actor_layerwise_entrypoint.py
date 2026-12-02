#!/usr/bin/env python3
"""V229 strictly READ-ONLY MASAC actor anatomy, real BMM learner on FP32 CUDA.
Observe mean/logstd and analytic P(|tanh(N(mu,std))|>0.99) without random draws.
Do not replace stochastic action with tanh(mean) during training.
"""
from pathlib import Path
import os,sys,runpy,json,math
ROOT=Path('/workspace/uav_v227_tanh_diagnosis_20261203')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu import v200_flexible_config as budget
assert 65536 not in budget.ALLOWED_REPLAY
budget.ALLOWED_REPLAY=(*budget.ALLOWED_REPLAY,65536)
import scripts.gpu.v214_observe_runner  # read-only critic action and safety probes
from scripts.gpu.v199_independent_bmm import IndependentBMMMASAC
import torch
LOG=Path(os.environ['V214_LOG_DIR'])/'v229_masac_actor_anatomy.jsonl'
SAVED=(1,2,4,8,16,32,64,96,128,160,192,256,320,384,448,512,704,896,1152,1600,2200,3200)
THRESH=math.atanh(.99)
FROZEN=None
old=IndependentBMMMASAC.update
@torch.no_grad()
def snap(self,obs):
 import torch
 pre1=[];post1=[];pre2=[];post2=[];raw=[]
 for i,a in enumerate(self.actors):
  x=obs[:,i].to(self.device).float()
  p1=a[0](x);h1=a[1](p1)
  p2=a[2](h1);h2=a[3](p2);z=a[4](h2)
  pre1.append(p1);post1.append(h1);pre2.append(p2);post2.append(h2);raw.append(z)
 z=torch.stack(raw,1)
 mu=z[...,0:2];rawls=z[...,2:4];ls=rawls.clamp(-20.,2.);std=ls.exp()
 scoreplus=(THRESH-mu)/std
 scoreminus=(-THRESH-mu)/std
 # analytical Normal CDF, no stochastic sample and no RNG drift
 p_bound=(1-torch.special.ndtr(scoreplus))+torch.special.ndtr(scoreminus)
 def stat(t):
  a=t.detach().float()
  return dict(mean=float(a.mean()),abs_mean=float(a.abs().mean()),
  abs_max=float(a.abs().max()),std=float(a.std(unbiased=False)))
 out={k:stat(torch.stack(v,1)) for k,v in [('linear1_pre',pre1),('relu1',post1),('linear2_pre',pre2),('relu2',post2)]}
 out.update(mu=stat(mu),raw_logstd=stat(rawls),clipped_logstd=stat(ls),std=stat(std),
   alpha=[float(x) for x in self.log_alpha.exp().detach()],target_entropy=self.target_entropy,
   deterministic_sat99=float((mu.tanh().abs()>.99).float().mean()),
   analytic_stochastic_sat99_probability=float(p_bound.mean()),
   logstd_at_upper_clip=float((rawls>2.).float().mean()),
   logstd_at_lower_clip=float((rawls< -20.).float().mean()),
   actor_grad_max_l2=max(float(torch.linalg.vector_norm(torch.cat([q.grad.flatten() for q in a.parameters() if q.grad is not None]))) for a in self.actors),
   raw_logits_dtype=str(z.dtype))
 return out
def patched(self,batch):
 global FROZEN
 if FROZEN is None:
  FROZEN=batch['observation'][:64].detach().clone().float().to(self.device)
 result=old(self,batch)
 if self.updates in SAVED:
  with torch.no_grad():
   v=snap(self,FROZEN)
  with LOG.open('a') as f:f.write(json.dumps(dict(updates=self.updates,mode='MASAC_VANILLA',stats=v),sort_keys=True)+'\n')
 return result
IndependentBMMMASAC.update=patched
if __name__=='__main__':
 sys.argv[0]=str(ROOT/'scripts/gpu/run_v151_episode_rollout.py')
 runpy.run_path(str(ROOT/'scripts/gpu/run_v151_episode_rollout.py'),run_name='__main__')
