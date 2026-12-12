"""Run exactly one named method on fixed real replay; never an automatic sweep."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import fcntl
import inspect
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from audit.v398_method_trials import methods
from baselines_clean import unified_e2e_train_eval_2xt4 as runner


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_digest(values):
    h=hashlib.sha256()
    for value in values:
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def scalar(x):
    return float(x.detach().cpu())


def input_for_actor(agent, obs):
    return agent._norm_obs(obs) if agent.trial_spec.family=='fast' else obs


@torch.no_grad()
def q_comparison(agent,data,cont,logits):
    obs=data['obs']
    alive=agent.adapter.get_alive_mask(obs,data.get('alive_mask'))
    valid=agent.adapter.get_valid_disc_mask(obs,alive,data.get('valid_disc_mask'))
    pi_idx=logits.masked_fill(~valid,-1e9).argmax(-1)
    pi_oh=F.one_hot(pi_idx,agent.disc_dim).float()
    pi_oh,_=agent.adapter.apply_discrete_dead_mask(pi_oh,pi_idx,alive)
    replay_oh=F.one_hot(data['act_disc'].long(),agent.disc_dim).float()
    state=agent._build_state(input_for_actor(agent,obs))
    pi_in=torch.cat([state,agent._pack_joint_action(agent.adapter.apply_continuous(cont,alive),pi_oh)],-1)
    replay_in=torch.cat([state,agent._pack_joint_action(data['act_cont'],replay_oh)],-1)
    if agent.trial_spec.family=='fast':
        qp=agent.critic.expected_q(agent.critic.q1_logits(pi_in))
        qr=agent.critic.expected_q(agent.critic.q1_logits(replay_in))
    else:
        qp=agent.critic.q1_forward(pi_in)
        qr=agent.critic.q1_forward(replay_in)
    world=alive.any(-1) & data.get('valid_mask',torch.ones(obs.shape[0],dtype=torch.bool,device=obs.device)).bool()
    return dict(q1_policy_mean=scalar(qp[world].mean()),q1_replay_mean=scalar(qr[world].mean()),
                q1_policy_minus_replay=scalar((qp-qr)[world].mean()),true_q_bias_measured=False)


def mapping_stats(agent,z,alive,mask):
    """True Jacobian of executed mapping; IG additionally reports its surrogate."""
    with torch.enable_grad():
        x=z.detach().clone().requires_grad_(True)
        a=x.clamp(-1,1) if agent.trial_spec.mapping=='ig' else methods.map_continuous(x,agent.trial_spec.mapping)
        executed=agent.adapter.apply_continuous(a,alive)
        rows=[]
        for k in range(agent.cont_dim):
            g,=torch.autograd.grad(executed[...,k].sum(),x,retain_graph=k+1<agent.cont_dim)
            rows.append(g.detach())
        jac=torch.stack(rows,dim=-2)
        norms=jac.norm(dim=-1)
        result={
            'definition':'row L2 norms of d(executed_continuous)/d(raw_z), includes disk/RF mapping',
            'row_norm_mean_active':scalar(norms[mask].mean()),
            'row_norm_min_active':scalar(norms[mask].min()),
            'row_norm_under1e6_pct_active':scalar(100*(norms[mask]<1e-6).float().mean()),
            'per_channel_mean':norms.mean((0,1)).cpu().tolist(),
            'ig_surrogate_is_true_jacobian':False if agent.trial_spec.mapping=='ig' else None,
        }
        if agent.trial_spec.mapping=='ig':
            result['ig_increase_Q_ratio_mean_abs']=scalar(((1-z)/2)[mask].abs().mean())
            result['ig_decrease_Q_ratio_mean_abs']=scalar(((z+1)/2)[mask].abs().mean())
        return result


def telemetry(agent,data,result=None,actual_gradient=None):
    obs=data['obs']
    with torch.no_grad():
        agent.actor.capture=True
        cont,logits=agent.actor(input_for_actor(agent,obs))
        raw=agent.actor.last_raw.detach()
        z=raw[...,:agent.cont_dim]
        features=agent.actor.last_features
        alive=agent.adapter.get_alive_mask(obs,data.get('alive_mask'))
        if 'valid_mask' in data:
            alive=alive & data['valid_mask'].bool().unsqueeze(-1)
        learned=torch.tensor(agent.adapter.learned_cont_mask,device=obs.device,dtype=torch.bool)
        mask=alive.unsqueeze(-1)&learned
        selected=cont[mask]
        valid=agent.adapter.get_valid_disc_mask(obs,alive,data.get('valid_disc_mask'))
        lp=logits.masked_fill(~valid,-1e9).log_softmax(-1)
        prob=lp.exp()
        entropy=-(prob*lp).sum(-1)
        head=agent.actor.head
        cw=head.weight[:agent.cont_dim]
        cb=head.bias[:agent.cont_dim]
        executed=agent.adapter.apply_continuous(cont,alive)
        row={
            'critic_updates':agent.update_steps,'actor_updates':agent.actor_update_count,
            'population':'all supplied replay observations, active learned axes, deterministic actor',
            'active_values':int(mask.sum()),'sat95_pct':scalar(100*(selected.abs()>.95).float().mean()),
            'sat99_pct':scalar(100*(selected.abs()>.99).float().mean()),
            'per_channel_sat99_pct':[scalar(100*(cont[...,k][mask[...,k]].abs()>.99).float().mean()) for k in range(agent.cont_dim)],
            'raw_abs_mean':scalar(z[mask].abs().mean()),'raw_abs_max':scalar(z[mask].abs().max()),
            'raw_outside_box_pct':scalar(100*(z[mask].abs()>1).float().mean()),
            'one_minus_action_squared_mean':scalar((1-selected.square()).mean()),
            'one_minus_action_squared_is_pre_adapter_mapping_derivative':agent.trial_spec.mapping=='tanh',
            'feature_norm_mean':scalar(features.norm(dim=-1).mean()),'feature_norm_max':scalar(features.norm(dim=-1).max()),
            'continuous_head_weight_norm':scalar(cw.norm()),'continuous_head_row_norms':cw.norm(dim=-1).cpu().tolist(),
            'continuous_head_bias_abs_max':scalar(cb.abs().max()),
            'continuous_head_weight_plus_bias_bound':(cw.norm(dim=-1)+cb.abs()).cpu().tolist(),
            'route_entropy_mean':scalar(entropy[alive].mean()),'route_max_probability_mean':scalar(prob.max(-1).values[alive].mean()),
            'executed_xy_norm_mean':scalar(executed[...,:2].norm(dim=-1)[alive].mean()),
            'finite':bool(torch.isfinite(raw).all() and torch.isfinite(cont).all()),
            'critic_comparison':q_comparison(agent,data,cont,logits),
        }
        if result is not None:
            row['losses']={k:scalar(v) for k,v in result.items()}
        if actual_gradient is not None:
            row['actual_actor_backward']=actual_gradient
    row['executed_mapping_jacobian']=mapping_stats(agent,z,alive,mask)
    assert row['finite']
    # Also catches nonfinite losses/metrics; NaN must fail rather than be hidden.
    json.dumps(row,allow_nan=False)
    agent.actor.last_raw=agent.actor.last_continuous=agent.actor.last_features=None
    agent.actor.capture=False
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--case',choices=methods.CASES,required=True)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--updates',type=int,default=1000)
    p.add_argument('--every',type=int,default=100)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if min(args.batch,args.updates,args.every)<1:
        p.error('batch, updates, every must be positive')
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    # Enforce sequential execution on this host even for accidental extra CLI.
    host_lock=Path(__file__).with_name('.single_trial.lock').open('a')
    fcntl.flock(host_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock=args.out.with_suffix(args.out.suffix+'.lock')
    with lock.open('x') as f:
        f.write(json.dumps(vars(args),default=str))
    runner.configure_strict_fp32()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device=runner.resolve_device(args.device)
    start=time.perf_counter()
    with np.load(args.dataset,allow_pickle=False) as arrays:
        temporal={k:torch.from_numpy(arrays[k]).to(device) for k in arrays.files}
    data={k:v.flatten(0,1).contiguous() for k,v in temporal.items()}
    count,nag,obsdim=data['obs'].shape
    spec=methods.CASES[args.case]
    agent=methods.build_trial(spec,num_agents=nag,obs_dim=obsdim,device=device,num_envs=temporal['obs'].shape[1])
    methods.fit_offline_normalizers(agent,temporal)
    initial_parameters_sha=tensor_digest(agent.actor.parameters())
    g=torch.Generator(device='cpu').manual_seed(args.seed+100000)
    schedule=torch.randint(count,(args.updates,args.batch),generator=g)
    schedule_sha=tensor_digest([schedule])
    schedule=schedule.to(device)
    # Independent of parameter initialization choices and of replay sampling.
    torch.manual_seed(args.seed+3000)
    report={
        'schema':'V398_SINGLE_METHOD_REAL_REPLAY','case':args.case,'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'method':asdict(spec),'learner_config':asdict(agent.cfg),'dataset_sha256':digest(args.dataset),
        'transitions':count,'temporal_shape':list(temporal['obs'].shape[:2]),
        'minibatch_schedule_sha256':schedule_sha,'minibatch_generator_seed':args.seed+100000,
        'initial_actor_parameters_sha256':initial_parameters_sha,
        'sampling_note':'same replay schedule across cases; actor warmup changes later Gumbel/noise stream consumption',
        'normalizer_note':'fit chronologically once on supplied replay; frozen during offline optimizer updates',
        'obs_count':scalar(agent.obs_norm.count),'reward_divisor':scalar(agent.rew_norm.get_scale()),
        'torch':torch.__version__,'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        'strict_fp32':torch.get_float32_matmul_precision()=='highest' and not torch.backends.cuda.matmul.allow_tf32,
        'sources_sha256':{str(Path(f).relative_to(Path.cwd())):digest(f) for f in [__file__,inspect.getfile(methods),inspect.getfile(methods.CanonicalMATD3FP32),inspect.getfile(methods.FastMATD3SimbaV2FP32),inspect.getfile(methods.ZeroDriftMaskedAdamFP32),inspect.getfile(methods.EmpiricalObsNormalizerFP32)]},
        'convergence_proven':False,'online_training':False,'zero_sync_claim':False,
        'production_default_changed':False,'whole_original_paper_algorithm_reproduction':False,
    }
    rows=[telemetry(agent,data)]
    print('V398_TRACE',json.dumps(rows[-1],allow_nan=False),flush=True)
    try:
        for i,indices in enumerate(schedule,1):
            batch={k:v[indices] for k,v in data.items()}
            measure=(i==1 or i%args.every==0 or i==args.updates)
            agent.actor.capture=measure
            result=agent.update(batch)
            gradient=None
            raw=agent.actor.last_raw
            if measure and raw is not None and raw.grad is not None:
                gradient={'population':'actual pre-optimizer actor minibatch',
                          'raw_continuous_grad_mean_abs':scalar(raw.grad[...,:4].abs().mean()),
                          'raw_discrete_grad_mean_abs':scalar(raw.grad[...,4:].abs().mean()),
                          'raw_grad_finite':bool(torch.isfinite(raw.grad).all())}
            agent.actor.last_raw=agent.actor.last_continuous=agent.actor.last_features=None
            if measure:
                rows.append(telemetry(agent,data,result,gradient))
                print('V398_TRACE',json.dumps(rows[-1],allow_nan=False),flush=True)
        report['trajectory']=rows
        report['wall_s']=time.perf_counter()-start
        report['all_parameters_fp32']=all(v.dtype==torch.float32 for v in agent.parameters())
        tmp=args.out.with_suffix(args.out.suffix+'.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        tmp.replace(args.out)
        lock.unlink()
        print('V398_COMPLETED',json.dumps({'case':args.case,'wall_s':report['wall_s'],'sat99_pct':rows[-1]['sat99_pct'],'actor_updates':agent.actor_update_count}),flush=True)
    except BaseException:
        # Keep lock and log on failure to prevent silently replacing evidence.
        raise


if __name__=='__main__':
    main()
