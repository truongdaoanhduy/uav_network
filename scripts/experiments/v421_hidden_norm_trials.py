#!/usr/bin/env python3
"""Real Warp/MATD3 hidden-norm trials; reduced diagnostics, not a 20k-episode result."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]

import numpy as np
import torch
import warp as wp

from baselines_clean.hidden_norm_v421 import KINDS
from baselines_clean.live_confirmation_reward_v421 import LiveConfirmationRewardV421
from baselines_clean.matd3_hidden_norm_v421 import HiddenNormMATD3V421
from baselines_clean.input_reward_norm_v421 import InputRewardNormMATD3V421
from baselines_clean.unified_e2e_agents_v414 import build_replay_buffer, sample_uniform_warmup_actions
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
from baselines_clean.runtime_guards_v421 import make_env_v421 as _make_env
from baselines_clean.transition_validation_v415 import validate_training_transition
from baselines_clean.v419_actor_bank import _atomic_json
from baselines_clean.journal_v420 import append_records
from baselines_clean.v419_wandb_training_hook import V419WandbTrainingHook


def linear_digest(module):
    h=hashlib.sha256()
    for layer in module.modules():
        if isinstance(layer,torch.nn.Linear):
            for value in (layer.weight,layer.bias):h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_trial(args,kind):
    random.seed(44);np.random.seed(44);torch.manual_seed(44)
    if args.device.startswith('cuda'):torch.cuda.manual_seed_all(44)
    device=torch.device(args.device)
    folder=args.output/kind;folder.mkdir()
    env=_make_env(use_warp=True,num_envs=args.num_envs,obs_dim=91,cont_dim=5,disc_dim=8,
        horizon=args.horizon,device=device,seed=44,reward_mode='auto',strict_host_checks=False,
        contact_rule=getattr(args,'contact_rule','v420'))
    refund_hook=LiveConfirmationRewardV421(env.world) if args.ds_reward=='live_delta_v421' else None
    obs=env.reset(seed=44)
    optional=args.obs_normalization or args.reward_normalization
    model_class=InputRewardNormMATD3V421 if optional else HiddenNormMATD3V421
    extra=(dict(obs_normalization=args.obs_normalization,reward_normalization=args.reward_normalization,
                normalizer_num_envs=args.num_envs) if optional else {})
    if getattr(args,'contact_rule','v420')=='v421_closed':
        extra['experiment_version']='V421_HIDDEN_NORM_CLOSED_CONTACT_1'
    model=model_class(num_agents=6,obs_dim=91,cont_dim=5,disc_dim=8,
        hidden_dims=(256,256),hidden_norm=kind,device=device,xy_geometry='radial_disk',
        tau=.01,pre_tanh_reg=.001,p_min_w=.025,p_max_w=.1,power_cap_w=.1,**extra)
    identity=dict(initial_observation_sha256=hashlib.sha256(obs.cpu().numpy().tobytes()).hexdigest(),
        initial_actor_linear_sha256=linear_digest(model.actor),config=asdict(model.cfg))
    identity['reward_contract']=dict(refund_hook.contract) if refund_hook else {'version':'V420_LOCKED'}
    contact_hook=getattr(env,'_closed_contact_rule_v421',None)
    identity['contact_contract']=dict(contact_hook.contract) if contact_hook else {'version':'V420_LOCKED'}
    _atomic_json(folder/'identity.json',identity)
    replay=build_replay_buffer(num_envs=args.num_envs,
        steps_per_env=max(2,math.ceil(args.replay_capacity/args.num_envs)),num_agents=6,
        obs_dim=91,cont_dim=5,disc_dim=8,device=device,boundary_capacity=max(1024,args.num_envs*32))
    hook_args=argparse.Namespace(checkpoint_dir=folder,wandb_online=False,compress_logs=False)
    hook=V419WandbTrainingHook(hook_args,seed=44,start_step=0,device=device)
    hook.attach(env,replay,model)
    episode_return=torch.zeros(args.num_envs,device=device)
    completed=torch.zeros((),device=device);return_sum=torch.zeros_like(completed)
    invalid=torch.zeros((),dtype=torch.bool,device=device)
    started=time.monotonic();updates=0;last_values={}
    try:
        for step in range(1,args.outer_steps+1):
            if step<=4:
                continuous,discrete=sample_uniform_warmup_actions(obs,model.adapter,8,xy_geometry='radial_disk')
            else:continuous,discrete=model.act(obs,explore=True)
            nxt,reward,terminated,truncated,done,info=env.step(continuous,discrete,auto_reset=True)
            validate_training_transition(obs,continuous,nxt,reward,info)
            hook.observe(info)
            if optional:model.update_normalizers(obs,reward,done)
            replay.add_step(obs=obs,act_cont=continuous,act_disc=discrete,reward=reward,
                next_obs=nxt,terminated=terminated,truncated=truncated)
            episode_return.add_(reward)
            ending=done.bool()
            return_sum.add_(torch.where(ending,episode_return,0.).sum())
            completed.add_(ending.float().sum())
            episode_return.masked_fill_(ending,0.)
            invalid|=(info['overflow']!=0).any() | (~torch.isfinite(reward)).any()
            obs=info['reset_obs']
            if step>4 and len(replay)>=args.batch_size:
                for _ in range(4):
                    hook.update(model.update(replay.sample(args.batch_size)));updates+=1
            if step%args.log_interval==0 or step==args.outer_steps:
                scalars=torch.stack([invalid.float(),completed,return_sum]+hook.extra_tensors()).cpu().tolist()
                if scalars[0]:raise RuntimeError('Invalid transition; inspect raw trace before continuing trials')
                last_values=hook.finish_window(scalars[3:])
                row=dict(step=step,env_step=step*args.num_envs,updates=updates,
                    completed_episodes=int(scalars[1]),
                    mean_completed_return=scalars[2]/scalars[1] if scalars[1] else None,
                    elapsed_s=time.monotonic()-started,diagnostics=last_values)
                append_records(folder/'windows.jsonl',[row])
                print(json.dumps(dict(norm=kind,**row),allow_nan=False),flush=True)
        model.save(folder/'learner.pt')
        validation=None
        if args.eval_episodes:
            model.eval()
            validation_env=_make_env(use_warp=True,num_envs=args.eval_episodes,obs_dim=91,
                cont_dim=5,disc_dim=8,horizon=args.horizon,device=device,seed=1000000044,
                reward_mode='auto',strict_host_checks=False,contact_rule=getattr(args,'contact_rule','v420'))
            eval_refund=LiveConfirmationRewardV421(validation_env.world) if refund_hook else None
            try:
                validation=evaluate_vectorized(model,validation_env,horizon=args.horizon,
                    seed=1000000044,eval_tail_silent_steps=0)
            finally:
                if eval_refund is not None:eval_refund.close()
                eval_contact=getattr(validation_env,'_closed_contact_rule_v421',None)
                if eval_contact is not None:eval_contact.close()
        result=dict(status='COMPLETE',norm=kind,**identity,outer_steps=args.outer_steps,
            env_steps=args.outer_steps*args.num_envs,updates=updates,
            elapsed_s=time.monotonic()-started,last_window=last_values,
            validation=validation,test1000_performed=False)
        _atomic_json(folder/'complete.json',result)
        return result
    finally:
        hook.close()
        if refund_hook is not None:refund_hook.close()
        if contact_hook is not None:contact_hook.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--norms',nargs='+',choices=KINDS,default=list(KINDS))
    p.add_argument('--outer-steps',type=int,default=1000)
    p.add_argument('--num-envs',type=int,default=32)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--replay-capacity',type=int,default=65536)
    p.add_argument('--horizon',type=int,default=1000)
    p.add_argument('--log-interval',type=int,default=50)
    p.add_argument('--eval-episodes',type=int,default=0)
    p.add_argument('--ds-reward',choices=('v420','live_delta_v421'),default='v420')
    p.add_argument('--obs-normalization',action='store_true')
    p.add_argument('--reward-normalization',action='store_true')
    contact=p.add_mutually_exclusive_group()
    contact.add_argument('--contact-rule',choices=('v420','v421_closed'),default=None)
    contact.add_argument('--contact-config',type=Path,default=None)
    args=p.parse_args(argv)
    from baselines_clean.contact_config_v421 import ContactRuleConfigV421
    cfg=(ContactRuleConfigV421.from_yaml(args.contact_config) if args.contact_config is not None
         else ContactRuleConfigV421(contact_rule=args.contact_rule or 'v420'))
    args.contact_rule=cfg.contact_rule
    if cfg.contact_rule=='v421_closed':
        from scripts.maintenance.verify_scenario_lock_v421 import check
        errors=check(ROOT)
        if errors:p.error('V421 contact lock failed: '+repr(errors))
    for field in ('outer_steps','num_envs','batch_size','replay_capacity','horizon','log_interval'):
        if getattr(args,field)<1:p.error(field+' must be positive')
    if len(set(args.norms))!=len(args.norms):p.error('Duplicate norm trials')
    if args.batch_size>max(2,math.ceil(args.replay_capacity/args.num_envs))*args.num_envs:
        p.error('Batch larger than replay capacity')
    if not 0<=args.eval_episodes<=1000:p.error('eval-episodes must be 0..1000')
    args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):raise FileExistsError('Choose an empty output directory')
    configure_strict_fp32()
    if args.device.startswith('cuda'):torch.cuda.set_device(torch.device(args.device))
    protocol=dict(schema='V421_HIDDEN_NORM_TRIALS_1',seed=44,utd=4,tau=.01,
        pre_tanh_reg=.001,world=cfg.version+' physics; reward='+args.ds_reward,xy='componentwise_tanh_then_unit_disk',
        architecture='Linear-Norm-ReLU, Linear-Norm-ReLU, Linear; original action adapter',
        torch=torch.__version__,warp=wp.__version__,
        reduced_diagnostic_protocol=not(args.num_envs==1024 and args.batch_size==2048
                                        and args.replay_capacity==1000000),
        arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        heldout_test_used_for_norm_selection=False)
    _atomic_json(args.output/'protocol.json',protocol)
    results=[]
    for kind in args.norms:
        result=run_trial(args,kind)
        if results:
            for key in ('initial_actor_linear_sha256','initial_observation_sha256'):
                if result[key]!=results[0][key]:raise RuntimeError('Unpaired trial initialization: '+key)
        results.append(result);_atomic_json(args.output/'results.json',dict(protocol=protocol,results=results))
        gc.collect()
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    return 0


if __name__=='__main__':raise SystemExit(main())
