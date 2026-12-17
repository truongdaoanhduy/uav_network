#!/usr/bin/env python3
"""Two fresh, serial processes; same initial state and independent Val bank."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from baselines_clean.pre_tanh_study_config_v421 import PreTanhStudyConfigV421

from baselines_clean.study_protocol_v421 import (freeze_config,check_config,validate_pre_tanh_result)

VARIANTS=('agent_mean','team_mean')


def atomic(path,data):
    from baselines_clean.v419_actor_bank import _atomic_json
    _atomic_json(path,data)


def prepare_bank(cfg,output,device):
    from scripts.eval_pool4000.case_bank_v421 import obtain_case_snapshot
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
    snapshot=obtain_case_snapshot(directory=output/'val_bank',seed=cfg.eval_seed_base,
        size=cfg.eval_episodes,protocol=PROTOCOL,device=device,horizon=cfg.horizon,
        evaluator_digest=evaluation_source_digest(),contact_rule=cfg.contact_rule)
    return snapshot['identity']


def run_variant(cfg,output,device,variant):
    import argparse
    from scripts.experiments import v421_hidden_norm_trials as trials
    from baselines_clean.pre_tanh_reduction_v421 import PreTanhReductionMATD3V421
    from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
    from scripts.eval_pool4000.bank_transfer_v421 import restore_bank_snapshot
    from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
    configure_strict_fp32()
    original_model=trials.HiddenNormMATD3V421
    original_replay=trials.build_replay_buffer
    original_eval=trials.evaluate_vectorized

    def model(**kwargs):
        kwargs['experiment_version']='V421_PRE_TANH_REDUCTION_CLOSED_CONTACT_1'
        return PreTanhReductionMATD3V421(pre_tanh_reduction=variant,**kwargs)

    def replay(**kwargs):
        kwargs['boundary_capacity']=kwargs['num_envs']*kwargs['steps_per_env']
        return original_replay(**kwargs)

    def evaluate(agent,env,**kwargs):
        from scripts.eval_pool4000.case_bank_v421 import obtain_case_snapshot
        from scripts.eval_pool4000.coordinator import evaluation_source_digest
        snapshot=obtain_case_snapshot(directory=output/'val_bank',seed=cfg.eval_seed_base,
            size=cfg.eval_episodes,protocol=PROTOCOL,device=device,horizon=cfg.horizon,
            evaluator_digest=evaluation_source_digest(),contact_rule=cfg.contact_rule)
        # The seed-bank sensor wraps the contact launch hook. Detach that
        # outer wrapper before the trial helper closes the contact hook.
        original_launch=env.world._launch
        try:
            identity=restore_bank_snapshot(env,snapshot)
            result=original_eval(agent,env,**kwargs)
            if result.get('eval_overflow')!=0:
                raise RuntimeError('Invalid validation: MAC overflow')
            result.update(seed_protocol=PROTOCOL,case_seeds=identity['case_seeds'],
                case_map_sha256=identity['case_map_sha256'])
            return result
        finally:
            env.world._launch=original_launch

    folder=output/variant
    folder.mkdir()
    args=argparse.Namespace(output=folder,device=device,num_envs=cfg.num_envs,
        horizon=cfg.horizon,ds_reward='v420',obs_normalization=False,reward_normalization=False,
        contact_rule=cfg.contact_rule,outer_steps=cfg.outer_steps,batch_size=cfg.batch_size,
        replay_capacity=cfg.replay_capacity,log_interval=cfg.log_interval,eval_episodes=cfg.eval_episodes)
    # Only this dedicated child uses the frozen trial helper's factories.
    # Restore all module bindings even on failure; no production factory changes.
    trials.HiddenNormMATD3V421=model
    trials.build_replay_buffer=replay
    trials.evaluate_vectorized=evaluate
    try:result=trials.run_trial(args,'none')
    finally:
        trials.HiddenNormMATD3V421=original_model
        trials.build_replay_buffer=original_replay
        trials.evaluate_vectorized=original_eval
    result.update(pre_tanh_reduction=variant,study_schema=cfg.schema,study_config=asdict(cfg),
        replay_boundary_capacity=cfg.actual_replay_capacity,
        baseline_formula_unchanged=(variant=='agent_mean'),heldout_used=False)
    atomic(folder/'RESULT.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/experiments/v421_pre_tanh_reduction.yaml')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--variant',choices=VARIANTS,help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    cfg=PreTanhStudyConfigV421.from_yaml(args.config)
    output=args.output.resolve()
    from scripts.maintenance.verify_scenario_lock_v421 import check
    if check(ROOT):raise ValueError('V421 contact lock is invalid')
    if args.variant:
        run_variant(cfg,output,args.device,args.variant)
        return 0
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):raise FileExistsError('Choose an empty study output directory')
    config_snapshot,config_sha256=freeze_config(cfg,output)
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    sources=['scripts/experiments/v421_hidden_norm_trials.py',
        'baselines_clean/matd3_benchmarl_fp32.py','baselines_clean/pre_tanh_reduction_v421.py',
        'baselines_clean/study_protocol_v421.py','baselines_clean/pre_tanh_study_config_v421.py',
        'scripts/experiments/v421_pre_tanh_reduction_trials.py']
    protocol=dict(config=asdict(cfg),config_sha256=config_sha256,config_snapshot=config_snapshot.name,variants=list(VARIANTS),
        evaluation_source_digest=evaluation_source_digest(),
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
        boundary_capacity=cfg.actual_replay_capacity,heldout_used=False,
        change='penalty mean over live agents versus mean over valid teams',
        runtime_isolated_by_variant=True)
    atomic(output/'PROTOCOL.json',protocol)
    # Finish the GPU case-bank child before either learner allocates CUDA state.
    identity=prepare_bank(cfg,output,args.device)
    atomic(output/'VAL_BANK_IDENTITY.json',identity)
    results=[]
    for variant in VARIANTS:
        check_config(config_snapshot,config_sha256)
        command=[sys.executable,str(Path(__file__).resolve()),'--variant',variant,
            '--config',str(config_snapshot),'--output',str(output),'--device',args.device]
        with (output/(variant+'.log')).open('w') as log:
            status=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
        if status:
            atomic(output/'STATUS.json',dict(status='FAILED',variant=variant,exit_code=status))
            raise RuntimeError('Study child failed: '+variant+'; inspect retained log')
        check_config(config_snapshot,config_sha256)
        result=json.loads((output/variant/'RESULT.json').read_text())
        validate_pre_tanh_result(result,cfg,variant)
        if results:
            for key in ('initial_observation_sha256','initial_actor_linear_sha256','contact_contract','reward_contract'):
                if result[key]!=results[0][key]:raise RuntimeError('Unpaired study identity: '+key)
            for key in ('case_seeds','case_map_sha256'):
                if result['validation'][key]!=results[0]['validation'][key]:
                    raise RuntimeError('Unpaired validation bank: '+key)
        results.append(result)
        atomic(output/'RESULTS.json',dict(protocol=protocol,results=results))
        print(json.dumps(dict(variant=variant,status='COMPLETE',updates=result['updates'])),flush=True)
    atomic(output/'STATUS.json',dict(status='COMPLETE',paired=True,variants=list(VARIANTS),
        heldout_used=False,convergence_claim=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
