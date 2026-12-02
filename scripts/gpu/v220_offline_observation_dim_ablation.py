#!/usr/bin/env python3
"""Offline 12-seed matrix to test whether 500 map features or high-dimensional critic are necessary to saturate.
Not baseline/environment training; heldout initial-state GPU observations only, random critic frozen.
"""
from pathlib import Path
import torch,warp as wp,sys,json
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from uav_network.algorithms.baselines.canonical_continuous import _plain_relu_mlp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import encode_actor_input_torch
def run():
 wp.init();torch.set_float32_matmul_precision('highest')
 p=GPUWorldV80Params.from_yaml(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',
                                 envs=64,device='cuda:0',seed=44)
 with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(torch.device('cuda:0')))):
  w=WarpParallelMissionV80(p);w.guard()
 orig=encode_actor_input_torch(wp.to_torch(w.buffers['obs']),wp.to_torch(w.buffers['mask']).float()).float()
 assert orig.shape==(64,6,553)
 out=[]
 for cond in ('all_features_zero','telemetry_only','low_dim_critic'):
  x=orig.clone()
  if cond=='all_features_zero': x.zero_()
  if cond=='telemetry_only':x[...,14:].zero_()
  if cond=='low_dim_critic':
   states=x[...,:14].reshape(64,84).contiguous()
  else:states=x.reshape(64,3318).contiguous()
  for seed in range(44,56):
   torch.manual_seed(seed)
   first_actor=_plain_relu_mlp(553,[256,256],2).to('cuda:0')
   random_critic=_plain_relu_mlp(states.shape[-1]+12,[256,256],1).to('cuda:0')
   for q in random_critic.parameters():q.requires_grad_(False)
   for optimizer_kind in ('adam','sgd'):
    actor=_plain_relu_mlp(553,[256,256],2).to('cuda:0')
    actor.load_state_dict(first_actor.state_dict())
    opt=(torch.optim.Adam(actor.parameters(),lr=3e-4) if optimizer_kind=='adam'
        else torch.optim.SGD(actor.parameters(),lr=3e-4))
    initial=float(actor(x[:,0]).abs().mean())
    joint=torch.zeros((64,6,2),device='cuda:0',dtype=torch.float32)
    for step in range(226):
     actions=torch.tanh(actor(x[:,0]))
     combined=joint.clone();combined[:,0]=actions
     inp=torch.cat([states,combined.flatten(start_dim=1)],dim=-1)
     loss=-random_critic(inp).mean()
     opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():
     z=actor(x[:,0]);a=torch.tanh(z)
     out.append(dict(condition=cond,seed=seed,optimizer=optimizer_kind,initial_abs_z=initial,
       after_abs_z=float(z.abs().mean()),saturation_abs_gt099=float((a.abs()>.99).float().mean()),
       initial_Q_trained=False,actor_updates=226))
   print(cond,seed,[(r['optimizer'],round(r['saturation_abs_gt099'],3)) for r in out[-2:]],flush=True)
 result=dict(purpose='Sufficient conditions for tanh saturation with fixed RANDOM Q and no reward/physics rollout',data=out,
  world_cuda_observations=True,true_RTX3060=True,train_baseline=False,actor_input_dim=553,
  seed_set=list(range(44,56)))
 file=Path('/workspace/v220_evidence/OFFLINE_OBSERVATION_CAUSAL_ABLATIONS_12SEEDS.json')
 file.write_text(json.dumps(result,indent=2)+'\n')
 for cond in ('all_features_zero','telemetry_only','low_dim_critic'):
  for kind in ('adam','sgd'):
   r=[i for i in out if i['condition']==cond and i['optimizer']==kind]
   print('SUMMARY',cond,kind,'mean_sat',round(sum(t['saturation_abs_gt099'] for t in r)/12,4),
         'all_components_sat_count',sum(t['saturation_abs_gt099']>=.99 for t in r),
         'initialZ',round(sum(t['initial_abs_z'] for t in r)/12,5))
if __name__=='__main__':run()
