#!/usr/bin/env python3
"""Isolated 8GB CUDA experiment adapter: V200 whitelist R=65536 only + read-only
per-layer actor snapshots on real replay batches. Frozen scenario/learner untouched."""
from pathlib import Path
import json,os,runpy,sys
ROOT=Path('/workspace/uav_v227_tanh_diagnosis_20261203')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu import v200_flexible_config as budget
assert 65536 not in budget.ALLOWED_REPLAY
budget.ALLOWED_REPLAY=(*budget.ALLOWED_REPLAY,65536)
import scripts.gpu.v214_observe_runner # read-only critic gradient + Warp shield capture
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3
import torch
SAVED=(1,2,4,8,16,32,64,96,128,160,192,256,320,384,448)
old=IndependentBMMMATD3.update
LOG=Path(os.environ['V214_LOG_DIR'])/'v228_actor_layers_replay_fixed.jsonl'
FIXED=None
@torch.no_grad()
def metric(t):
 a=t.abs().float().reshape(-1)
 return dict(mean_abs=round(float(a.mean()),7),max_abs=round(float(a.max()),7),
  p95_abs=round(float(torch.quantile(a,0.95)),7), frac_abs_gt1=round(float((a>1).float().mean()),6),
  frac_abs_gt3=round(float((a>3).float().mean()),6))
@torch.no_grad()
def act_layers(self,x):
 layers={}
 a1_pre=[];a1=[];a2_pre=[];a2=[];z=[]
 for i,actor in enumerate(self.actors):
  ob=x[:,i].to(self.device,dtype=torch.float32)
  p1=actor[0](ob);r1=actor[1](p1)
  p2=actor[2](r1);r2=actor[3](p2)
  p3=actor[4](r2)
  a1_pre.append(p1);a1.append(r1);a2_pre.append(p2);a2.append(r2);z.append(p3)
 zz=torch.stack(z,1)
 rawyy=zz.tanh()
 eff=zz/zz.abs().mean(dim=-1,keepdim=True).clamp_min(1.)
 yy=eff.tanh()
 for k,v in [('input',x),('linear1',torch.stack(a1_pre,1)),('relu1',torch.stack(a1,1)),
             ('linear2',torch.stack(a2_pre,1)),('relu2',torch.stack(a2,1)),('pre_tanh',zz)]:
  layers[k]=metric(v)
 layers['raw_sat099']=float((rawyy.abs()>.99).float().mean())
 layers['effective_pre_tanh_mean_abs']=float(eff.abs().mean())
 layers['effective_pre_tanh_max_abs']=float(eff.abs().max())
 layers['sat099']=float((yy.abs()>.99).float().mean())
 layers['sat0999']=float((yy.abs()>.999).float().mean())
 layers['tanh_derivative_mean']=float((1-yy.square()).mean())
 layers['mean_pre_tanh_xy']=[float(t) for t in zz.mean((0,1))]
 return layers

def patched_update(self,batch):
 global FIXED
 if FIXED is None:
  # Capture fixed FP32 REPLAY batch slice once, independent of future optimizer changes.
  FIXED=batch['observation'][:64].detach().clone().float().to(self.device)
 ret=old(self,batch)
 if self.updates in SAVED:
  with torch.no_grad():
   d=act_layers(self,FIXED)
   params={}
   for k in ('0.weight','2.weight','4.weight','0.bias','2.bias','4.bias'):
    vec=torch.stack([dict(a.named_parameters())[k].detach().float().abs().max() for a in self.actors])
    params[k+'.max_abs']=round(float(vec.max()),7)
   d['params_max_abs']=params
   d['actor_grads_l2']=[round(float(torch.linalg.vector_norm(torch.cat(grads)) if (grads:=[q.grad.flatten() for q in a.parameters() if q.grad is not None]) else torch.tensor(0.0,device=self.device)),7) for a in self.actors]
   d['actor_optimizer_type']=type(self.actor_opts[0]).__name__
   d['optimizer_eps']=float(self.actor_opts[0].defaults.get('eps',0))
   d['obs_mean']=float(FIXED.mean())
  with LOG.open('a') as f:f.write(json.dumps(dict(updates=int(self.updates),mode=os.environ.get('V228_MODE'),stats=d),sort_keys=True)+'\n')
 return ret
IndependentBMMMATD3.update=patched_update

# V228 SOP/TD3+ experimental actor output normalization from Wang et al. ICML2020.
# Applied identically to behavior actor, target actor, and differentiable policy loss.
# The original canonical loss, scenario and replay implementation remain unchanged.
import scripts.gpu.v199_independent_bmm as bmm
_base_fwd=bmm._fwd
_actor_module_ids=set()
def sop_fwd(nets,inputs):
 raw=_base_fwd(nets,inputs)
 if id(nets) in _actor_module_ids:
  return raw/raw.abs().mean(dim=-1,keepdim=True).clamp_min(1.)
 return raw
_orig_init=bmm.IndependentBMMMATD3.__init__
def init_sop(self,*args,**kwargs):
 _orig_init(self,*args,**kwargs)
 _actor_module_ids.add(id(self.actors))
 _actor_module_ids.add(id(self.target_actors))
bmm.IndependentBMMMATD3.__init__=init_sop
bmm._fwd=sop_fwd

if __name__=='__main__':
 sys.argv[0]=str(ROOT/'scripts/gpu/run_v151_episode_rollout.py')
 runpy.run_path(str(ROOT/'scripts/gpu/run_v151_episode_rollout.py'),run_name='__main__')
