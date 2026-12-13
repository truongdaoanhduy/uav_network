"""V413 real Warp Neighbor82 end-to-end 1000-step scenario, scripted observation-only policy.
Covers reset -> PHY/MAC HELLO/DATA/ACK -> DS/targets -> reward/energy -> episode end -> masked reset.
No learned policy/20k training claim. Not UavNetSim parity.
"""
import argparse, math, json, time
from pathlib import Path
import torch, warp as wp
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter

p=argparse.ArgumentParser()
p.add_argument('--device',default='cuda:0')
p.add_argument('--envs',type=int,default=16)
p.add_argument('--ticks',type=int,default=1000)
p.add_argument('--horizon',type=int,default=1000)
p.add_argument('--output',required=True)
a=p.parse_args()
dev=torch.device(a.device)
start=time.perf_counter()
world=WarpOneHopZeroSyncAdapter(num_envs=a.envs,device=dev,seed=44,horizon=a.horizon,
    obs_schema_v404='v395_91d', strict_host_checks=False)
obs=world.reset(seed=44)
assert obs.shape==(a.envs,6,91)
u=torch.arange(6,device=dev,dtype=torch.float32).view(1,6)
reward_sum=torch.zeros((),dtype=torch.float32,device=dev)
completed=torch.zeros((),dtype=torch.int64,device=dev)
invalid=torch.zeros((),dtype=torch.bool,device=dev)
last_info=None
for tick in range(a.ticks):
    mask=obs[...,-8:] > .5
    alive=obs[...,9]>.5
    best_peer=mask[...,1:7].int().argmax(-1)+1
    dst=torch.where(mask[...,7],7,
        torch.where(mask[...,1:7].any(dim=-1),best_peer,0))
    dst=torch.where(alive,dst,0).to(torch.int32)
    act=torch.zeros((a.envs,6,5),dtype=torch.float32,device=dev)
    act[...,0]=.18*torch.sin(u*.71+tick*.19)
    act[...,1]=.18*torch.cos(u*.83+tick*.21)
    act[...,2:5]=.8
    act=torch.where(alive.unsqueeze(-1),act,torch.zeros_like(act))
    nxt,r,term,trunc,done,info=world.step(act,dst,auto_reset=True)
    reward_sum=reward_sum+r.sum()
    completed=completed+done.to(torch.int64).sum()
    invalid=invalid|(~torch.isfinite(nxt)).any()|(~torch.isfinite(r)).any()|(info['overflow']!=0).any()
    obs=info['reset_obs']
    last_info=info
    if tick in (0,99,249,499,749,999) or tick==a.ticks-1:
        wp.synchronize_device(a.device)
        print('E2E',tick+1,'of',a.ticks,
            'finished_episodes',int(completed.item()),
            'invalid',bool(invalid.item()),
            'mean_reward_sum',float(reward_sum.item())/a.envs,
            'gcs_offered',int(wp.to_torch(world.world.network.data['pdr_gcs_offered']).sum()),
            'gcs_received',int(wp.to_torch(world.world.network.data['pdr_gcs_received']).sum()),
            flush=True)
assert not bool(invalid.item()),'Nonfinite observation/reward or MAC overflow'
assert bool(torch.isfinite(obs).all())
assert int(completed.item())>0,'No episode boundary / auto reset exercised'
summary={
'kind':'V413 scripted observation-only long-horizon simulation; NO RL optimizer',
'device':str(dev),'envs':a.envs,'global_ticks':a.ticks,'per_episode_horizon':a.horizon,
'observation_shape':tuple(obs.shape),'episode_boundaries':int(completed.item()),
'reward_sum':float(reward_sum.item()),'overflow':int(wp.to_torch(world.world.network.data['overflow']).sum()),
'final_offered_to_gcs':int(wp.to_torch(world.world.network.data['pdr_gcs_offered']).sum()),
'final_received_at_gcs':int(wp.to_torch(world.world.network.data['pdr_gcs_received']).sum()),
'elapsed_s':round(time.perf_counter()-start,2),
'last_info_fields':sorted(list(last_info.keys()))
}
Path(a.output).write_text(json.dumps(summary,indent=2)+'\n')
print('V413_LONG_HORIZON_REAL_WARP_FULLFLOW_PASS',json.dumps({k:v for k,v in summary.items() if k!='last_info_fields'}),flush=True)
