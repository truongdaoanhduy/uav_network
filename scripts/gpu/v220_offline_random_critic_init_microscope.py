#!/usr/bin/env python3
"""OFFLINE MECHANISTIC MICROSCOPE: true GPU initial Warp observations, static random critic, no RL environment steps.
Not a baseline trainer, not Val100, no mission metrics. Tests PyTorch default init and Adam vs SGD.
"""
from pathlib import Path
import json,math,sys,time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import torch,warp as wp
from torch import nn
from uav_network.algorithms.baselines.canonical_continuous import _plain_relu_mlp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import encode_actor_input_torch

def main():
 assert torch.cuda.is_available()
 torch.set_float32_matmul_precision('highest')
 wp.init()
 params=GPUWorldV80Params.from_yaml(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',
         envs=64,device='cuda:0',seed=44)
 with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(torch.device('cuda:0')))):
  world=WarpParallelMissionV80(params);world.guard()
 raw_obs=wp.to_torch(world.buffers['obs'])
 obs=encode_actor_input_torch(raw_obs,wp.to_torch(world.buffers['mask']).float()).float()
 assert obs.shape==(64,6,553)
 state=obs.reshape(64,-1)
 obs_i=obs[:,0,:]
 action_joint=torch.zeros((64,6,2),device='cuda:0',dtype=torch.float32)
 dev='cuda:0'
 record=[];num_steps=226
 # Frozen critic actions Q(s, a_i, a_-i) with no reward and NO replay change.
 for seed in range(44,56):
  torch.manual_seed(seed)
  actor_init=_plain_relu_mlp(553,[256,256],2).to(dev)
  critic=_plain_relu_mlp(3318+12,[256,256],1).to(dev)
  for p in critic.parameters():p.requires_grad_(False)
  with torch.no_grad():
   actor_init_abs=float(actor_init(obs_i).abs().mean())
   q_input=torch.cat((state,action_joint.reshape(64,12)),dim=-1)
   q_initial=float(critic(q_input).mean())
  for kind in ['adam','sgd']:
   actor=_plain_relu_mlp(553,[256,256],2).to(dev)
   actor.load_state_dict(actor_init.state_dict())
   optim=torch.optim.Adam(actor.parameters(),lr=.0003) if kind=='adam' else torch.optim.SGD(actor.parameters(),lr=.0003)
   snapshots=[]
   for it in range(num_steps+1):
    if it in (0,16,32,64,112,226):
     with torch.no_grad():
      z=actor(obs_i); a=torch.tanh(z)
      snapshots.append(dict(it=it,z_abs=float(z.abs().mean()),sat_component_gt099=float((a.abs()>.99).float().mean()),
                            tanh_jac_mean=float((1-a.square()).mean())))
    if it==num_steps:break
    z=actor(obs_i)
    a=torch.tanh(z)
    # Agent-0 action substituted into fixed joint sample as in MATD3 actor loss
    joint=action_joint.clone()
    joint[:,0,:]=a
    q=critic(torch.cat((state,joint.reshape(64,12)),dim=-1))
    loss=-q.mean()
    optim.zero_grad(set_to_none=True)
    loss.backward()
    optim.step()
   record.append(dict(seed=seed,optimizer=kind,critic_trained=False,
                      actor_and_critic_default_pytorch_initialization=True,
                      original_actor_init_z_abs=actor_init_abs,
                      q_initial=q_initial,actor_update_count=num_steps,
                      snapshots=snapshots))
  print('SEED_DONE',seed,[(r['optimizer'],round(r['snapshots'][-1]['sat_component_gt099'],3),round(r['snapshots'][-1]['z_abs'],3)) for r in record[-2:]],flush=True)
 result=dict(description='OFFLINE causal intervention with real CUDA initial observations; static random untrained Q1 and synthetic fixed other-agent actions',
             true_warp_initial_obs=True,worlds=64,single_agent_per_seed=True,
             critic_input_dims=3330,actor_input_dims=553,action_total_dims=12,
             source_algo_sha='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135',
             fixed_state_replay_not_real_training=True,actor_steps=226,seed_set=list(range(44,56)),record=record)
 out=Path('/workspace/v220_evidence/OFFLINE_RANDOM_CRITIC_ADAM_SGD_12SEEDS.json')
 out.write_text(json.dumps(result,indent=2)+'\n')
 print('OFFLINE_SEED_BATCH_PASS')
 for k in ['adam','sgd']:
  subset=[r for r in record if r['optimizer']==k]
  print('SUMMARY',k,'mean_sat',sum(r['snapshots'][-1]['sat_component_gt099'] for r in subset)/len(subset),
       'sat100_seeds',sum(r['snapshots'][-1]['sat_component_gt099']>=.99 for r in subset),
       'mean_z',sum(r['snapshots'][-1]['z_abs'] for r in subset)/len(subset))
if __name__=='__main__':main()
