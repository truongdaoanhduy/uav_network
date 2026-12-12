"""V395 exact MATD3: RTX3060 strict-FP32 real Neighbor82 tanh saturation probe.

Reports pre-tanh actor logits, tanh derivatives (not only clipped actions),
and gradients of pre-tanh actor logits during real on-GPU learner updates.
No source model modifications. CPU/GPU test results are never conflated.
"""
import argparse, json, math, os, time
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(20, repeat=True)
from pathlib import Path
import torch
import baselines_clean.unified_e2e_train_eval_2xt4 as runner

p=argparse.ArgumentParser()
p.add_argument('--num-envs',type=int,default=16)
p.add_argument('--outer-steps',type=int,default=80)
p.add_argument('--batch-size',type=int,default=128)
p.add_argument('--warmup-outer-steps',type=int,default=8)
p.add_argument('--log-every',type=int,default=5)
p.add_argument('--seed',type=int,default=44)
p.add_argument('--out',type=Path,default=Path('/workspace/v395-matd3-gpu/results/matd3_tanh_sat_3060.json'))
args=p.parse_args()
assert torch.cuda.is_available(), 'CUDA unavailable: refusing CPU substitution'
runner.configure_strict_fp32()
assert torch.get_float32_matmul_precision()=='highest'
torch.manual_seed(args.seed)
device=torch.device('cuda:0')
CUDA_NAME=torch.cuda.get_device_name(device)
snapshots=[]
grad_snapshots=[]
actor_grad_buf={}
agent_holder={}

def metrics(obs,agent,where,n):
    with torch.no_grad():
        obs=obs.to(device=device,dtype=torch.float32)
        bsz,agents,od=obs.shape
        actor=agent.actor
        if actor.share_actor:
            ids=actor._agent_eye.unsqueeze(0).expand(bsz,-1,-1)
            raw=actor.mlp(torch.cat([obs,ids],dim=-1).reshape(bsz*agents,-1)).reshape(bsz,agents,-1)[...,:agent.cont_dim]
        else:
            raw=actor.mlp(obs.transpose(0,1).contiguous()).transpose(0,1)[...,:agent.cont_dim]
        pre=raw.float()
        t=pre.tanh()
        der=1-t.square()
        # No inverse tanh: direct access to actor logits (pre-activation).
        data={
            'stage':where,'step':int(n),'batch':bsz,'cuda_device':CUDA_NAME,
            'pre_tanh_abs_max':float(pre.abs().max().item()),
            'pre_tanh_abs_mean':float(pre.abs().mean().item()),
            'pre_tanh_abs_gt2_pct':float(100*(pre.abs()>2).float().mean().item()),
            'pre_tanh_abs_gt3_pct':float(100*(pre.abs()>3).float().mean().item()),
            'pre_tanh_abs_gt5_pct':float(100*(pre.abs()>5).float().mean().item()),
            'tanh_abs_gt095_pct':float(100*(t.abs()>.95).float().mean().item()),
            'tanh_abs_gt099_pct':float(100*(t.abs()>.99).float().mean().item()),
            'tanh_derivative_mean':float(der.mean().item()),
            'tanh_derivative_below_0p01_pct':float(100*(der<.01).float().mean().item()),
            'obs_abs_max':float(obs.abs().max().item()),
            'per_channel_abs_z':pre.abs().mean(dim=(0,1)).tolist(),
            'per_channel_z_abs_gt3_pct':(100*(pre.abs()>3).float().mean(dim=(0,1))).tolist(),
            'per_channel_derivative_mean':der.mean(dim=(0,1)).tolist(),
            'max_cuda_allocated_mib':round(torch.cuda.max_memory_allocated(device)/(1024*1024),2),
        }
        snapshots.append(data)
        print('ACTOR_SATURATION',json.dumps(data,sort_keys=True),flush=True)
        return data

original_build=runner.build_agent

def tracked_build_agent(*a,**kw):
    agent=original_build(*a,**kw)
    if kw.get('algo')!='matd3':
        return agent
    agent_holder['agent']=agent
    raw_hook={'raw':None}
    if hasattr(agent.actor,'mlp'):
        def after_raw(module,inp,out):
            if out.requires_grad:
                out.retain_grad()
                raw_hook['raw']=out
        agent.actor.mlp.register_forward_hook(after_raw)
    base_act=agent.act
    count=[0]
    def instrumented_act(obs,**kwargs):
        count[0]+=1
        if count[0]==1 or count[0]%max(1,args.log_every)==0:
            metrics(obs,agent,'real_world_pre_action',count[0])
        return base_act(obs,**kwargs)
    agent.act=instrumented_act
    base_update=agent.update
    count_u=[0]
    def instrumented_update(batch):
        raw_hook['raw']=None
        out=base_update(batch)
        count_u[0]+=1
        if count_u[0]==1 or count_u[0]%max(1,args.log_every)==0:
            metrics(batch['obs'],agent,'train_replay_after_update',count_u[0])
            with torch.no_grad():
                x=raw_hook['raw']
                if x is not None and x.grad is not None:
                    g=x.grad[..., :agent.cont_dim]
                    grad_data={
                        'updates':count_u[0],
                        'actor_pre_tanh_grad_abs_mean':float(g.abs().mean().item()),
                        'actor_pre_tanh_grad_abs_max':float(g.abs().max().item()),
                        'actor_pre_tanh_grad_abs_below_1e_minus_8_pct':float(100*(g.abs()<1e-8).float().mean().item()),
                        'actor_pre_tanh_grad_finite':bool(torch.isfinite(g).all().item()),
                    }
                    grad_snapshots.append(grad_data)
                    print('PRE_TANH_GRAD',json.dumps(grad_data,sort_keys=True),flush=True)
                else:
                    print('PRE_TANH_GRAD_PENDING_DELAYED_ACTOR',count_u[0],flush=True)
        return out
    agent.update=instrumented_update
    return agent

runner.build_agent=tracked_build_agent
runner_args=runner.build_parser().parse_args([
 '--algo','matd3','--mode','single_gpu','--device','cuda:0',
 '--seed',str(args.seed),'--num-envs',str(args.num_envs),
 '--replay-steps-per-env',str(max(128,args.outer_steps+8)),
 '--batch-size',str(args.batch_size),'--outer-steps',str(args.outer_steps),
 '--warmup-outer-steps',str(args.warmup_outer_steps),
 '--utd','1','--eval-envs','0','--eval-interval','0','--horizon','1000',
 '--log-interval',str(args.log_every),'--use-warp-world'])
t0=time.perf_counter()
s=runner.run_training_process(runner_args,train_device_str='cuda:0',seed=args.seed)
torch.cuda.synchronize()
elapsed=time.perf_counter()-t0
data={
 'schema':'V395_ACTUAL_GPU_REAL_NEIGHBOR82_MATD3_TANH_PROBE',
 'cuda_device':CUDA_NAME,
 'torch':torch.__version__,
 'torch_cuda_version':torch.version.cuda,
 'strict_fp32':True,'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,
 'seed':args.seed,'num_envs':args.num_envs,'outer_steps':args.outer_steps,
 'updates':s.total_updates,'total_env_steps':s.total_env_steps,
 'time_seconds':elapsed,
 'snapshots':snapshots,'gradient_snapshots':grad_snapshots,
 'peak_gpu_allocated_mib':round(torch.cuda.max_memory_allocated()/(1024*1024),2),
 'peak_gpu_reserved_mib':round(torch.cuda.max_memory_reserved()/(1024*1024),2),
 'last_eval':s.last_eval
}
args.out.parent.mkdir(exist_ok=True,parents=True)
args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
print('V395_GPU_MATD3_SATURATION_PROBE_PASS',str(args.out),'UPDATES',s.total_updates,'CUDA',CUDA_NAME,flush=True)
