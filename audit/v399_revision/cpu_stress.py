"""Sequential, bounded CPU fixed-replay comparisons with reproducible schedules.

Uses the verified V398 replay, not the missing newly collected V399 dataset.
It measures numerical behavior of production learners, not UAV task quality.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from baselines_clean.unified_e2e_train_eval_2xt4 import build_agent, configure_strict_fp32
from audit.v397_followup.audit_replay_v397 import audit as audit_replay

CASES={
    'matd3_vanilla':('matd3','vanilla',{}),
    'matd3_q1':('matd3','q1_layernorm',{}),
    'fast_vanilla':('fast_matd3_simbav2','vanilla',{}),
    'fast_stable':('fast_matd3_simbav2','v399_stable',{}),
    'fast_stable_uncapped':('fast_matd3_simbav2','v399_stable',{'actor_head_bound_max':0.}),
    'masac_q1':('masac','q1_layernorm',{}),
    'flash_deterministic':('flash_masac_dist','vanilla',{}),
}
DATA_SHA='7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d'


def state_hash(value):
    h=hashlib.sha256()
    def walk(v):
        if isinstance(v,torch.Tensor):
            h.update(str((tuple(v.shape),str(v.dtype))).encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):h.update(str(k).encode());walk(v[k])
        elif isinstance(v,(list,tuple)):
            for x in v:walk(x)
        else:h.update(repr(v).encode())
    walk(value);return h.hexdigest()


def fit_once(agent,temporal):
    if agent.cfg.use_obs_norm:
        obs=temporal['obs'];alive=agent.adapter.get_alive_mask(obs)
        agent.obs_norm.update(obs,mask=alive & temporal['valid_mask'].bool().unsqueeze(-1))
    if agent.cfg.use_reward_norm:
        for t in range(temporal['obs'].shape[0]):
            agent.rew_norm.update(temporal['reward'][t],
                temporal['terminated'][t].bool()|temporal['truncated'][t].bool())


@torch.no_grad()
def measure(agent,data):
    raw=data['obs'];alive=agent.adapter.get_alive_mask(raw)
    mask=(alive & data['valid_mask'].bool().unsqueeze(-1)).unsqueeze(-1)
    mask=mask & torch.tensor(agent.adapter.learned_cont_mask).view(1,1,-1)
    obs=agent.obs_norm.normalize(raw) if agent.cfg.use_obs_norm else raw
    sac='SAC' in type(agent).__name__
    z=agent.actor(obs)[0] if sac else agent.actor(obs,return_pre_tanh=True)[2]
    z=z[mask];a=z.tanh()
    result=dict(critic_updates=agent.update_steps,population='all valid/alive learned components; deterministic actor mean for SAC',
        measured_components=z.numel(),sat95_pct=float((a.abs()>.95).float().mean()*100),
        sat99_pct=float((a.abs()>.99).float().mean()*100),max_abs_z=float(z.abs().max()),
        component_tanh_grad_mean=float((1-a.square()).mean()),
        actor_parameters_sha256=state_hash(agent.actor.state_dict()),
        nonfinite_parameters=sum(int((~torch.isfinite(p)).sum()) for p in agent.parameters()))
    if hasattr(agent.actor,'cont_head_bound_norm'):
        head=agent.actor.head;c=agent.cont_dim
        bounds=(head.weight[:c].norm(dim=-1)+head.bias[:c].abs()) if agent.share_actor else (head.weight[:,:,:c].norm(dim=1)+head.bias[:,:,:c].squeeze(1).abs())
        result['max_head_weight_plus_bias']=float(bounds.max())
        result['mean_head_weight_plus_bias']=float(bounds.mean())
    if hasattr(agent,'head_bound_activation_count'):
        result['head_bound_activations']=int(agent.head_bound_activation_count)
    return result


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    lock=(args.out.parent/'.cpu_stress_sequential.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    configure_strict_fp32(deterministic=True);torch.set_num_threads(2)
    digest=hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if digest!=DATA_SHA:raise ValueError('Unexpected replay hash')
    with np.load(args.dataset,allow_pickle=False) as ar:
        temporal={k:torch.from_numpy(ar[k].copy()) for k in ar.files}
    data={k:v.flatten(0,1).contiguous() for k,v in temporal.items()}
    data['act_disc']=data['act_disc'].long()
    (args.out/'INPUT_AUDIT.json').write_text(json.dumps(audit_replay(args.dataset),indent=2)+'\n')
    schedule=torch.randint(data['obs'].shape[0],(args.updates,args.batch),
        generator=torch.Generator().manual_seed(args.seed+100000))
    np.save(args.out/'minibatch_schedule.npy',schedule.numpy(),allow_pickle=False)
    summary=dict(schema='V399R1_CPU_FIXED_REPLAY',dataset_sha256=digest,
        torch=torch.__version__,device='cpu',seed=args.seed,batch=args.batch,
        updates=args.updates,repeats=args.repeats,schedule_sha256=state_hash(schedule),
        algorithm_random_seed=args.seed+3000,normalizers='chronological once; frozen during updates',
        scope='CPU numeric stability and same-environment repeatability; not mission convergence or CUDA verification',
        original_V399_benchmark_exact_reproduction=False,results=[])
    for case in args.cases:
        algo,preset,extra=CASES[case]
        runs=[]
        for repeat in range(args.repeats):
            started=time.perf_counter()
            agent=build_agent(algo,True,6,90,4,8,torch.device('cpu'),args.seed,
                num_envs=8,q1_preset=preset,deterministic=True,**extra)
            fit_once(agent,temporal)
            rows=[measure(agent,data)]
            actor_updates=0;diag_total=0.;sat_weighted=0.
            torch.manual_seed(args.seed+3000)
            trace=args.out/f'{case}_repeat{repeat}.jsonl'
            with trace.open('x') as f:
                f.write(json.dumps(rows[0])+'\n');f.flush()
                for step,indices in enumerate(schedule,1):
                    batch={k:v[indices] for k,v in data.items()}
                    metrics=agent.update(batch)
                    if any(not torch.isfinite(v).all() for v in metrics.values()):
                        raise RuntimeError(f'Nonfinite metric {case} {repeat} {step}')
                    count=float(metrics['actor_diagnostics_count'])
                    actor_updates+=int(count>0)
                    diag_total+=count;sat_weighted+=float(metrics['actor_sat99'])*count
                    if step%100==0 or step==args.updates:
                        row=measure(agent,data);rows.append(row)
                        f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
                        print(json.dumps(dict(case=case,repeat=repeat,**row)),flush=True)
                        if row['nonfinite_parameters']:raise RuntimeError('Nonfinite parameters')
            state=dict(model=agent.state_dict(),actor_opt=agent.actor_opt.state_dict(),
                critic_opt=agent.critic_opt.state_dict(),update_steps=agent.update_steps)
            for key in ('alpha_c_opt','alpha_d_opt'):
                opt=getattr(agent,key,None)
                if opt is not None:state[key]=opt.state_dict()
            run=dict(repeat=repeat,config=asdict(agent.cfg),trajectory=rows,
                final_state_sha256=state_hash(state),actor_update_calls=actor_updates,
                training_actor_sat99_weighted_pct=100*sat_weighted/max(1,diag_total),
                measured_training_components=diag_total,wall_s=time.perf_counter()-started)
            (args.out/f'{case}_repeat{repeat}.json').write_text(json.dumps(run,indent=2,allow_nan=False)+'\n')
            if repeat==0:agent.save(args.out/f'{case}_native.pt')
            runs.append(run);del agent
        result=dict(case=case,repeat_state_hashes=[r['final_state_sha256'] for r in runs],
            bitwise_state_repeat=all(r['final_state_sha256']==runs[0]['final_state_sha256'] for r in runs),
            final=runs[0]['trajectory'][-1],actor_update_calls=runs[0]['actor_update_calls'])
        summary['results'].append(result)
        (args.out/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        print('CASE_COMPLETE '+json.dumps(result),flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cases',nargs='+',choices=tuple(CASES),default=list(CASES))
    p.add_argument('--updates',type=int,default=300);p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seed',type=int,default=44);p.add_argument('--repeats',type=int,default=2)
    a=p.parse_args()
    if min(a.updates,a.batch,a.repeats)<1:p.error('updates/batch/repeats must be positive')
    run(a)
