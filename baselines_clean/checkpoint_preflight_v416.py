"""Read-only logical validation before full-session state is restored.

This prevents partial mutation on validation failures. Hardware/allocation errors
during subsequent device copies are not claimed to be transactional rollbacks.
"""
from dataclasses import asdict
import random
import math
import numpy as np
import torch


def validate_optimizer_v416(optimizer,saved,label):
    if not isinstance(saved,dict) or not isinstance(saved.get('state'),dict):
        raise ValueError(f'Checkpoint {label} optimizer state missing')
    groups=saved.get('param_groups')
    if not isinstance(groups,list) or len(groups)!=len(optimizer.param_groups):
        raise ValueError(f'Checkpoint {label} optimizer group count mismatch')
    all_ids=[]
    for group,actual in zip(groups,optimizer.param_groups):
        ids=group.get('params') if isinstance(group,dict) else None
        if not isinstance(ids,list) or len(ids)!=len(actual['params']):
            raise ValueError(f'Checkpoint {label} optimizer parameter count mismatch')
        all_ids.extend(ids)
        for key,param in zip(ids,actual['params']):
            values=saved['state'].get(key,{})
            if not isinstance(values,dict):raise ValueError(f'Checkpoint {label} optimizer parameter state invalid')
            if hasattr(optimizer,'num_agents'):
                expected=(optimizer.num_agents,) if optimizer.num_agents else ()
                step=values.get('step')
                from baselines_clean.zero_drift_adam_fp32 import validate_adam_clock_v421
                try:validate_adam_clock_v421(step,expected)
                except ValueError as exc:
                    raise ValueError(f'Checkpoint {label} optimizer step invalid: {exc}') from exc
                if not {'exp_avg','exp_avg_sq'}.issubset(values):
                    raise ValueError(f'Checkpoint {label} optimizer moments missing')
            for name in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
                if name in values:
                    value=values[name]
                    if (not isinstance(value,torch.Tensor) or value.shape!=param.shape or value.dtype!=param.dtype
                            or (value.is_floating_point() and not bool(torch.isfinite(value).all()))):
                        raise ValueError(f'Checkpoint {label} optimizer {name} dtype/shape/finite mismatch')
    if len(set(all_ids))!=len(all_ids) or not set(saved['state']).issubset(all_ids):
        raise ValueError(f'Checkpoint {label} optimizer parameter identity mismatch')


def validate_synthetic_state_v416(env,state):
    dims=(env.num_envs,env.num_agents,env.obs_dim,env.cont_dim,env.disc_dim,env.horizon)
    if not isinstance(state,dict) or state.get('schema')!='V395_SYNTH_ENV_STATE' or tuple(state.get('dims',()))!=dims:
        raise ValueError('Synthetic checkpoint schema/dimensions mismatch')
    for key in ('pos','vel','battery','step_count','overflow','aoi','coverage',
                'cum_energy','cum_collisions','gcs_offered','gcs_received','inflight_q'):
        src=state.get(key);dst=getattr(env,'_'+key)
        if not isinstance(src,torch.Tensor) or src.shape!=dst.shape or src.dtype!=dst.dtype:
            raise ValueError(f'Synthetic checkpoint {key} dtype/shape mismatch')
    gen_state=state.get('gen_state')
    if not isinstance(gen_state,torch.Tensor):raise ValueError('Synthetic checkpoint gen_state invalid')
    torch.Generator(device=env.device).set_state(gen_state.cpu())


def preflight_full_checkpoint_v416(ckpt,agent,replay,env,device):
    from baselines_clean.diagnostic_state_v421 import validate_diagnostic_state,validate_window_state
    if ckpt.get('training_diagnostics_state_v421') is not None:
        from baselines_clean.v419_wandb_three_sections import TRAIN_DIAGNOSTICS
        validate_diagnostic_state(ckpt['training_diagnostics_state_v421'],num_envs=env.num_envs,
            keys=('critic_loss','actor_loss',*TRAIN_DIAGNOSTICS),warp=hasattr(env,'world'))
    if ckpt.get('training_window_state_v421') is not None:
        validate_window_state(ckpt['training_window_state_v421'])
    if ckpt.get('training_top20_state') is not None:
        from baselines_clean.top20_preflight_v420 import validate_top20_state,checkpoint_top20_metadata
        validate_top20_state(ckpt['training_top20_state'], start_step=ckpt.get('step', -1),
                            expected_meta=checkpoint_top20_metadata(ckpt))
    ag=ckpt.get('agent_state')
    if not isinstance(ag,dict) or ag.get('config')!=asdict(agent.cfg):
        raise ValueError('Checkpoint learner config mismatch')
    actual=agent.state_dict();saved=ag.get('model_state_dict')
    if not isinstance(saved,dict) or set(saved)!=set(actual):
        raise ValueError('Checkpoint model tensor names mismatch')
    for key,dst in actual.items():
        src=saved[key]
        if (not isinstance(src,torch.Tensor) or src.dtype!=dst.dtype
                or (src.is_floating_point() and not bool(torch.isfinite(src).all()))):
            raise ValueError(f'Checkpoint model {key} dtype/finite mismatch')
        if src.shape!=dst.shape:
            if key not in ('rew_norm.G_r','env_noise_scales') or src.ndim!=dst.ndim or src.shape[0]<=0 or src.shape[1:]!=dst.shape[1:]:
                raise ValueError(f'Checkpoint model {key} shape mismatch')
    validate_optimizer_v416(agent.actor_opt,ag.get('actor_opt'),'actor')
    validate_optimizer_v416(agent.critic_opt,ag.get('critic_opt'),'critic')
    for c in (ag.get('update_steps'),ckpt.get('step'),ckpt.get('total_updates')):
        if type(c) is not int or c<0:raise ValueError('Checkpoint progress counters invalid')
    best_raw=ckpt.get('best_eval_return',-float('inf'))
    if isinstance(best_raw,bool) or not isinstance(best_raw,(int,float)):
        raise ValueError('Checkpoint best_eval_return invalid')
    best=float(best_raw)
    if math.isnan(best) or best==float('inf'):
        raise ValueError('Checkpoint best_eval_return invalid')
    replay.validate_state_dict(ckpt.get('replay_state'))
    env.validate_state_dict(ckpt.get('env_state'))
    obs=ckpt.get('obs')
    if (not isinstance(obs,torch.Tensor) or tuple(obs.shape)!=(env.num_envs,env.num_agents,env.obs_dim)
            or obs.dtype!=torch.float32 or not bool(torch.isfinite(obs).all())):
        raise ValueError('Checkpoint policy observation dtype/shape/finite mismatch')
    rng=ckpt.get('rng_states')
    if not isinstance(rng,dict):raise ValueError('Checkpoint RNG states missing')
    try:
        random.Random(0).setstate(rng['python'])
        np.random.RandomState(0).set_state(rng['numpy'])
        t_cpu=rng.get('torch_cpu')
        if not isinstance(t_cpu,torch.Tensor):raise ValueError('Checkpoint CPU RNG missing')
        torch.Generator(device='cpu').set_state(t_cpu.cpu())
        if device.type=='cuda':
            t_cuda=rng.get('torch_cuda')
            if not isinstance(t_cuda,torch.Tensor):raise ValueError('Checkpoint CUDA RNG missing')
            torch.Generator(device=device).set_state(t_cuda.cpu())
    except (ValueError,TypeError,RuntimeError,KeyError) as exc:
        raise ValueError('Checkpoint RNG state incompatible') from exc
