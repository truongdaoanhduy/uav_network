"""Bounded one-seed CPU UAV prototype; existing V399R1 World is external."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from .experiment import seed_cpu,load_config,make_agent,measure,state_hash,write_json
from .replay import JointReplay


def connect_world(root):
    root=root.resolve()
    for sub in (root,root/'research/zhang_xue/src'):
        if not sub.is_dir():raise ValueError('Missing World source: '+str(sub))
        sys.path.insert(0,str(sub))
    from .world_adapter import CPUWorldAdapter
    return CPUWorldAdapter


@torch.no_grad()
def evaluate(agent,World,envs,horizon,seed):
    numpy_state=np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+800000)
            env=World(envs,device='cpu',seed=seed,horizon=horizon,strict_host_checks=True)
            obs=env.reset();returns=torch.zeros(envs);final_info={};states=[];outside=[]
            active=torch.ones(envs,dtype=torch.bool);lengths=torch.zeros(envs,dtype=torch.int64)
            for _ in range(horizon):
                # Already-done World slots retain reward/telemetry. Count each episode once.
                states.append(obs[active].clone())
                cont,disc=agent.act(obs,deterministic=True)
                active_agents=active[:,None]&agent.alive(obs)
                outside.append((cont[...,:2].square().sum(-1)>1)[active_agents])
                obs,reward,_,_,done,info=env.step(cont,disc,auto_reset=False)
                returns[active]+=reward[active];lengths+=active.to(torch.int64)
                for key in ('coverage','aoi','gcs_offered','gcs_received'):
                    if key not in final_info:final_info[key]=info[key].clone()
                    else:final_info[key][active]=info[key][active]
                active&=~done.bool()
                if not active.any():break
            offered=final_info['gcs_offered'].sum();received=final_info['gcs_received'].sum()
            outside_values=torch.cat(outside)
            result=dict(return_by_env=returns.tolist(),mean_return=float(returns.mean()),
                        length_by_env=lengths.tolist(),
                        mean_coverage=float(final_info['coverage'].mean()),
                        mean_blackout_age_steps=float(final_info['aoi'].mean()),
                        horizon_gcs_received=float(received),horizon_gcs_offered=float(offered),
                        undrained_reception_ratio=float(received/offered) if offered>0 else None,
                        mean_command_xy_outside_unit_disk_pct=float(outside_values.float().mean()*100) if outside_values.numel() else None,
                        policy_diagnostics=measure(agent,{'obs':torch.cat(states)},seed),
                        scope='Same-seed deterministic policy at finite horizon; no TTL drain, no multi-seed ranking')
            del env;gc.collect()
            return result
    finally:np.random.set_state(numpy_state)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True);p.add_argument('--world-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=44)
    p.add_argument('--steps',type=int,default=512);p.add_argument('--warmup',type=int,default=64)
    p.add_argument('--num-envs',type=int,default=4);p.add_argument('--horizon',type=int,default=200)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--capacity',type=int,default=4096)
    p.add_argument('--eval-horizon',type=int,default=128);a=p.parse_args()
    if min(a.warmup,a.num_envs,a.horizon,a.batch,a.capacity,a.eval_horizon)<1 or a.steps<=a.warmup:
        p.error('positive budgets required; steps must exceed warmup')
    a.out.mkdir(parents=True,exist_ok=False);seed_cpu(a.seed)
    algo,cfg,doc=load_config(a.config)
    if (cfg.agents,cfg.obs_dim,cfg.cont_dim,cfg.disc_dim,cfg.alive_index)!=(6,90,4,8,9):
        raise ValueError('This World adapter needs the explicit 6-agent Neighbor82 hybrid layout')
    World=connect_world(a.world_root)
    env=World(a.num_envs,device='cpu',seed=a.seed,horizon=a.horizon,strict_host_checks=True)
    obs=env.reset();agent=make_agent(algo,cfg,a.seed)
    replay=JointReplay(a.capacity,a.seed)
    warmup_rng=torch.Generator().manual_seed(a.seed+200000)
    episode_returns=torch.zeros(a.num_envs);completed=[];train_trace=[];probe=None
    initial=None;warmup_sha=None;started=time.perf_counter()
    files={}
    for pattern in ('scripts/gpu/*.py','research/zhang_xue/src/zhang_xue/**/*.py'):
        for f in sorted(a.world_root.glob(pattern)):
            files[str(f.relative_to(a.world_root))]=hashlib.sha256(f.read_bytes()).hexdigest()
    write_json(a.out/'WORLD_SOURCE_MANIFEST.json',files)
    protocol=dict(algorithm=algo,config=asdict(cfg),base_seed=a.seed,repeats=1,
                  args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                  world_source_hash=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
                  world_source_patterns=['scripts/gpu/*.py','research/zhang_xue/src/zhang_xue/**/*.py'],
                  world_params=asdict(env.world.params),torch=torch.__version__,device='cpu',
                  scope='Bounded prototype on real CPU World; no convergence or robustness claim')
    write_json(a.out/'PROTOCOL.json',protocol)
    torch.manual_seed(a.seed+3000)
    with (a.out/'train_trace.jsonl').open('x') as f:
        for step in range(1,a.steps+1):
            old=obs.clone()
            if step<=a.warmup:
                cont=2*torch.rand((a.num_envs,cfg.agents,cfg.cont_dim),generator=warmup_rng)-1
                cont=agent.canonical_cont(cont,old)
                scores=torch.rand((a.num_envs,cfg.agents,cfg.disc_dim),generator=warmup_rng)
                disc=scores.masked_fill(~agent.valid_routes(old),-1).argmax(-1)
            else:cont,disc=agent.act(old)
            next_obs,reward,terminated,truncated,done,info=env.step(cont,disc,auto_reset=True)
            transition=dict(obs=old,next_obs=next_obs.clone(),act_cont=cont,act_disc=disc,
                            reward=reward,terminated=terminated.bool(),truncated=truncated.bool(),
                            valid_mask=~info['overflow'].bool())
            if any(not torch.isfinite(v).all() for v in transition.values() if v.is_floating_point()):
                raise FloatingPointError('Nonfinite World transition')
            replay.add(transition)
            if step<=a.warmup:
                agent.obs_stats.observe(old,agent.alive(old)&transition['valid_mask'][:,None])
            episode_returns+=reward
            for i in done.bool().nonzero().flatten().tolist():
                completed.append(float(episode_returns[i]));episode_returns[i]=0
            obs=info['reset_obs'].clone()  # Bellman replay keeps pre-reset next_obs above.
            if step==a.warmup:
                probe={k:v.clone() for k,v in replay.written().items()}
                warmup_sha=state_hash(probe)
                initial=evaluate(agent,World,a.num_envs,a.eval_horizon,a.seed)
                write_json(a.out/'EVAL_INITIAL.json',initial)
            metrics=agent.update(replay.sample(a.batch)) if step>a.warmup else {}
            if step%64==0 or step==a.steps:
                row=dict(step=step,joint_transitions=step*a.num_envs,replay_size=replay.size,
                         completed_episodes=len(completed),update_metrics=metrics,
                         diagnostics=measure(agent,probe or {'obs':old},a.seed))
                train_trace.append(row);f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
                print(json.dumps({'step':step,'critic_updates':agent.critic_updates,
                    **row['diagnostics']['deterministic_mean']['overall']}),flush=True)
                if row['diagnostics']['nonfinite_parameters']:raise FloatingPointError('Nonfinite learner')
    final=evaluate(agent,World,a.num_envs,a.eval_horizon,a.seed)
    torch.save(agent.checkpoint(),a.out/'learner.pt')
    write_json(a.out/'RESULT.json',dict(protocol=protocol,elapsed_s=time.perf_counter()-started,
               warmup_replay_sha256=warmup_sha,initial_evaluation=initial,final_evaluation=final,
               completed_training_episode_returns=completed,critic_updates=agent.critic_updates,
               actor_updates=agent.actor_updates,final_training_diagnostics=train_trace[-1]['diagnostics'],
               checkpoint_scope='Learner only; World, replay and collector RNG are not serialized'))
    print('COMPLETED '+str(a.out),flush=True)


if __name__=='__main__':main()
