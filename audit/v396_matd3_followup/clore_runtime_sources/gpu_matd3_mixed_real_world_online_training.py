"""V395 diagnostic: genuine Neighbor82 Warp CPU World + real CUDA MATD3 learner/replay.

World executes on CPU because CUDA Warp mission_v79 compiler is independently being
investigated. Actor, critic, gradients, replay *all reside on RTX3060 CUDA*.
Not a claim of full CUDA World throughput or sustained convergence.
"""
import argparse,json,time
from pathlib import Path
import torch
from baselines_clean.unified_e2e_train_eval_2xt4 import (
    _make_env,build_agent,build_replay_buffer,sample_uniform_warmup_actions,configure_strict_fp32)

p=argparse.ArgumentParser()
p.add_argument('--envs',type=int,default=16)
p.add_argument('--steps',type=int,default=128)
p.add_argument('--batch',type=int,default=128)
p.add_argument('--warmup',type=int,default=16)
p.add_argument('--every',type=int,default=16)
p.add_argument('--seed',type=int,default=44)
p.add_argument('--out',default='/workspace/v395-matd3-gpu/results/matd3_cpu_world_cuda_learner_e16_s128.json')
a=p.parse_args()
assert torch.cuda.is_available()
configure_strict_fp32()
torch.manual_seed(a.seed)
dc=torch.device('cuda:0');pc=torch.device('cpu')
env=_make_env(use_warp=True,num_envs=a.envs,obs_dim=90,cont_dim=4,disc_dim=8,horizon=1000,
              device=pc,seed=a.seed,reward_mode='zhang_oracle_v392')
obs_cpu=env.reset(seed=a.seed)
agent=build_agent('matd3',True,6,env.obs_dim,4,8,device=dc,seed=a.seed)
replay=build_replay_buffer(a.envs,max(a.steps+8,128),6,env.obs_dim,4,8,device=dc,boundary_capacity=256)
assert replay.obs.device.type=='cuda'
records=[];grad_records=[];hooks={}

def keep_raw(m,inp,out):
    if out.requires_grad:
        out.retain_grad()
        hooks['raw']=out
agent.actor.mlp.register_forward_hook(keep_raw)
def get_metrics(step,where,obs):
    with torch.no_grad():
        obs=obs.to(dc)
        b,n,d=obs.shape
        eye=agent.actor._agent_eye.unsqueeze(0).expand(b,-1,-1)
        z=agent.actor.mlp(torch.cat([obs,eye],-1).reshape(b*n,-1)).reshape(b,n,-1)[...,:4]
        t=z.tanh();der=1-t.square()
        r={'step':step,'where':where,'max_abs_pre_tanh':z.abs().max().item(),
            'mean_abs_pre_tanh':z.abs().mean().item(),
            'frac_abs_pre_tanh_gt2_pct':100*(z.abs()>2).float().mean().item(),
            'frac_abs_pre_tanh_gt3_pct':100*(z.abs()>3).float().mean().item(),
            'frac_abs_pre_tanh_gt5_pct':100*(z.abs()>5).float().mean().item(),
            'frac_abs_tanh_gt095_pct':100*(t.abs()>.95).float().mean().item(),
            'frac_abs_tanh_gt099_pct':100*(t.abs()>.99).float().mean().item(),
            'mean_tanh_derivative':der.mean().item(),
            'per_channel_abs_z':z.abs().mean((0,1)).tolist(),
            'per_channel_frac_z_gt3':(100*(z.abs()>3).float().mean((0,1))).tolist(),
            'peak_cuda_allocated_mib':round(torch.cuda.max_memory_allocated()/2**20,2)}
        records.append(r)
        print('MIXED_REAL_WORLD_CUDA_SAT',json.dumps(r),flush=True)
        return r

get_metrics(0,'initial_cpu_world_reset_cuda_actor',obs_cpu)
updates=0;t0=time.perf_counter();lastloss={}
for step in range(1,a.steps+1):
    obs_gpu=obs_cpu.to(dc,dtype=torch.float32)
    with torch.no_grad():
        if step<=a.warmup:
            cont,disc=sample_uniform_warmup_actions(obs_gpu,agent.adapter,8,xy_geometry='box')
        else:
            cont,disc=agent.act(obs_gpu,explore=True)
    next_obs_cpu,reward_cpu,term_cpu,trunc_cpu,done_cpu,info=env.step(
        cont.detach().to(pc),disc.detach().to(pc),auto_reset=True)
    replay.add_step(obs_gpu,cont,reward_cpu.to(dc),next_obs_cpu.to(dc),
                    term_cpu.to(dc),trunc_cpu.to(dc),act_disc=disc)
    obs_cpu=info['reset_obs']
    if step>a.warmup and len(replay)>=a.batch:
        hooks['raw']=None
        loss=agent.update(replay.sample(a.batch))
        updates+=1
        if step==a.warmup+1 or step%a.every==0:
            lastloss={k:float(v.item()) for k,v in loss.items()}
            raw=hooks.get('raw')
            if raw is not None and raw.grad is not None:
                g=raw.grad[...,:4]
                gr={'step':step,'actor_update':updates,'abs_grad_mean':g.abs().mean().item(),
                    'abs_grad_max':g.abs().max().item(),
                    'grad_below_1e-8_pct':100*(g.abs()<1e-8).float().mean().item(),
                    'finite':bool(torch.isfinite(g).all().item())}
                grad_records.append(gr)
                print('MIXED_CUDA_ACTOR_GRAD',json.dumps(gr),flush=True)
    if step in (1,a.warmup) or step%a.every==0 or step==a.steps:
        get_metrics(step,'after_online_training_step',obs_cpu)
torch.cuda.synchronize()
report={'schema':'V395_NEIGHBOR82_CPU_WORLD_MATD3_ACTOR_CRITIC_REPLAY_CUDA',
 'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'seed':a.seed,
 'world_device':'cpu','actor_critic_replay_device':'cuda:0','strict_fp32':True,
 'source_match':'SHA256-verified V395 four-algo commit 5ac7855',
 'envs':a.envs,'steps':a.steps,'updates':updates,'total_world_transitions':a.steps*a.envs,
 'batch_size':a.batch,'wall_seconds':time.perf_counter()-t0,
 'peak_cuda_mib':torch.cuda.max_memory_allocated()/2**20,
 'final_metrics':records[-1],'all_saturation_metrics':records,
 'all_gradient_metrics':grad_records,'last_learner_metrics':lastloss,
 'limitation':'Not fully CUDA World; Warp mission_v79 CUDA kernel still compiling separately.'}
Path(a.out).parent.mkdir(exist_ok=True,parents=True)
Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print('MIXED_WORLD_GPU_MATD3_LEARNER_DONE',json.dumps({'steps':a.steps,'updates':updates,
 'initial_sat_pct':records[0]['frac_abs_tanh_gt099_pct'],
 'final_sat_pct':records[-1]['frac_abs_tanh_gt099_pct'],
 'final_mean_tanh_derivative':records[-1]['mean_tanh_derivative'],
 'peak_vram_mib':report['peak_cuda_mib'],'out':a.out}),flush=True)
