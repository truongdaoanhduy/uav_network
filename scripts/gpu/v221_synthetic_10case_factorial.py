#!/usr/bin/env python3
"""V221 12-case mechanistic *synthetic Q* factorial at V157 true Warp initial observations.

NOT trained critic nor real reward; controlled differentiable Q functions reveal sufficiency
and what cannot be inferred from user-supplied 10-case table. No change to vanilla baseline.
"""
from __future__ import annotations
from pathlib import Path
import json,math,sys
import torch,warp as wp
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from uav_network.algorithms.baselines.canonical_continuous import _plain_relu_mlp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import encode_actor_input_torch

CASES=[
 ('C0_outward_adam','original', 'adam','default','outward',.03,1e-8,0),
 ('C1_outward_sgd','original','sgd','default','outward',.03,1e-8,0),
 ('C2_tiny_outward_adam','original','adam','default','outward',.0015,1e-8,0),
 ('C3_clean_10D','clean10','adam','default','outward',.03,1e-8,0),
 ('C4a_DDPG_last_init','original','adam','small_ddpg','outward',.03,1e-8,0),
 ('C4b_orthogonal_last_init','original','adam','orthogonal_small','outward',.03,1e-8,0),
 ('C5_interior_Q','original','adam','default','interior',.03,1e-8,0),
 ('C5b_interior_plus_bias_no_alias','original','adam','default','interior_bias',.03,1e-8,0),
 ('C5c_interior_target02_no_alias','original','adam','default','interior02',.03,1e-8,0),
 ('C6_aliased_physically_faithful_Q','original','adam','default','alias_faithful',.03,1e-8,0),
 ('C7_aliased_plus_Q_approx_bias','original','adam','default','alias_bias',.03,1e-8,0),
 ('C8_entropy_like_penalty','original','adam','default','outward',.03,1e-8,.2),
 ('C9_pretanh_L2','original','adam','default','outward',.03,1e-8,.001),
 ('C10_Adam_eps001','original','adam','default','outward',.03,1e-2,0),
]
def get_physics_q(a,alias):
 # a -> radial disk projection -> acceleration clip 1/3; scaled to normalized v_max units
 norm=torch.linalg.vector_norm(a,dim=-1,keepdim=True)
 u=a/torch.maximum(norm,torch.ones_like(norm))
 if alias:
  radial=torch.linalg.vector_norm(u,dim=-1,keepdim=True)
  u=u*torch.minimum(torch.ones_like(radial),(1/3)/radial.clamp_min(1e-12))
 # Interior target (0.20,0.20) with magnitude0.283 inside permitted radius 1/3
 return -((u-torch.tensor([.20,.20]))**2).sum(-1).mean()
def main():
 torch.set_num_threads(1)
 assert torch.cuda.is_available()
 wp.init()
 w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(
 ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',
 envs=64,device='cuda:0',seed=44))
 with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(torch.device('cuda:0')))):
  w.guard()
 obs=encode_actor_input_torch(wp.to_torch(w.buffers['obs']),wp.to_torch(w.buffers['mask']).float()).float().cpu()
 assert obs.shape==(64,6,553)
 raw=obs[:,0,:].clone()
 rows=[]
 for name,input_kind,opt_kind,init_kind,q_kind,q_slope,eps,reg in CASES:
  torch.manual_seed(44)
  if input_kind=='clean10':
   # Isolated data dimension with independent 10-D N(0,1), not same observation!
   x=torch.randn((64,10),dtype=torch.float32)
  else:x=raw
  model=_plain_relu_mlp(x.shape[-1],[256,256],2)
  if init_kind=='small_ddpg':
   torch.nn.init.uniform_(model[-1].weight,-.003,.003)
   torch.nn.init.uniform_(model[-1].bias,-.003,.003)
  elif init_kind=='orthogonal_small':
   torch.nn.init.orthogonal_(model[-1].weight,gain=.01)
   torch.nn.init.zeros_(model[-1].bias)
  optimizer=(torch.optim.Adam(model.parameters(),lr=.0003,eps=eps)
   if opt_kind=='adam' else torch.optim.SGD(model.parameters(),lr=.0003))
  snapshots={}
  for t in range(151):
   if t in (0,1,10,50,100,150):
    with torch.no_grad():
     z=model(x);a=z.tanh()
     snapshots[str(t)]=dict(z_abs=float(z.abs().mean()),
       sat=float((a.abs()>.99).float().mean()),
       disk_out=float((a.norm(dim=-1)>1).float().mean()))
   if t==150:break
   z=model(x);a=torch.tanh(z)
   if q_kind=='outward':q=q_slope*a.sum(-1).mean()
   elif q_kind=='interior':q=-((a-.5)**2).mean()
   elif q_kind=='interior02':q=-((a-.2)**2).sum(-1).mean()
   elif q_kind=='interior_bias':q=-((a-.2)**2).sum(-1).mean()+q_slope*a.sum(-1).mean()
   elif q_kind in ('alias_faithful','alias_bias'):
    q=get_physics_q(a,alias=True)
    if q_kind=='alias_bias':q=q+q_slope*a.sum(-1).mean()
   else:raise RuntimeError(q_kind)
   loss=-q
   if name=='C8_entropy_like_penalty':
    # Isolated squashing Jacobian loss; NOT full stochastic SAC objective.
    log_jac=2*(math.log(2)-z-torch.nn.functional.softplus(-2*z))
    loss-=reg*log_jac.mean()
   if name=='C9_pretanh_L2':
    loss+=reg*z.square().mean()
   optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
  rows.append(dict(name=name,input_kind=input_kind,optimizer=opt_kind,
   last_layer_init=init_kind,q_objective=q_kind,q_slope=q_slope,
   Adam_eps=eps,regularizer=reg,steps=150,snapshots=snapshots))
  print(name,'initial',round(snapshots['0']['z_abs'],3),
   'z150',round(snapshots['150']['z_abs'],3),
   'sat',round(snapshots['150']['sat'],4),
   'diskout',round(snapshots['150']['disk_out'],4),flush=True)
 o=Path('/workspace/v221_evidence/V221_SYNTHETIC_Q_14_FACTORIAL_REAL_WARP_INIT_CPU_FP32_SEED44.json')
 o.parent.mkdir(parents=True,exist_ok=True)
 o.write_text(json.dumps(dict(
   scope='CPU FP32 actor-only optimization on real initial 64 Warp worlds, SYNTHETIC analytic critic Q; not real pretrained critic nor physical reward/Val100',
   initial_observations_from_Warp=True,seed=44,optimizer_lr=.0003,
   actors_architecture='Plain ReLU [256,256,2]',num_cases=len(CASES),rows=rows),indent=2)+'\n')
 print('PASS_SYNTHETIC_FACTORIAL_14_CONDITIONS',len(rows),flush=True)
if __name__=='__main__':main()
