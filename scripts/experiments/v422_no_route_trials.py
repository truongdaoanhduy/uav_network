#!/usr/bin/env python3
"""Compare frozen V421 policies on paired V421/V422 worlds in serial child processes."""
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
from baselines_clean.no_route_config_v422 import NoRouteStudyConfigV422
from baselines_clean.study_protocol_v421 import (freeze_config,check_config,validate_network_result)
VARIANTS=('legacy_v421','v422_no_route')


def atomic(path,data):
    from baselines_clean.v419_actor_bank import _atomic_json
    _atomic_json(path,data)


def bank(cfg,directory,device):
    from scripts.eval_pool4000.case_bank_v421 import obtain_case_snapshot
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
    return obtain_case_snapshot(directory=directory,seed=cfg.seed_base,size=cfg.episodes,
        protocol=PROTOCOL,device=device,horizon=cfg.horizon,
        evaluator_digest=evaluation_source_digest(),contact_rule=cfg.contact_rule)


def freeze_checkpoint(source,destination):
    data=Path(source).read_bytes()
    destination=Path(destination)
    with destination.open('xb') as stream:stream.write(data)
    return hashlib.sha256(data).hexdigest()


def run_case(checkpoint,folder,cfg,variant,device):
    import torch
    from baselines_clean.pre_tanh_reduction_v421 import (
        PreTanhReductionConfigV421,PreTanhReductionMATD3V421)
    from baselines_clean.runtime_guards_v421 import make_env_v421
    from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
    from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
    from baselines_clean.v419_deferred_eval_metrics import V419EvalProbe
    from baselines_clean.no_route_world_v422 import NoRouteWorldV422
    from scripts.eval_pool4000.bank_transfer_v421 import restore_bank_snapshot
    if variant not in VARIANTS:raise ValueError('Unknown V422 network variant')
    folder=Path(folder);checkpoint=Path(checkpoint)
    folder.mkdir(parents=True,exist_ok=False)
    # Capture the bytes actually used, even if a live input path changes later.
    private_checkpoint=folder/'input_checkpoint.pt'
    checkpoint_sha256=freeze_checkpoint(checkpoint,private_checkpoint)
    configure_strict_fp32()
    if str(device).startswith('cuda'):torch.cuda.set_device(torch.device(device))
    snapshot=bank(cfg,folder.parent/'case_bank',str(device))
    payload=torch.load(private_checkpoint,map_location='cpu',weights_only=False)
    model_cfg=PreTanhReductionConfigV421(**payload['config'])
    if model_cfg.experiment_version!='V421_PRE_TANH_REDUCTION_CLOSED_CONTACT_1':
        raise ValueError('V422 study requires an explicitly closed-contact V421 policy')
    agent=PreTanhReductionMATD3V421(model_cfg,device=device)
    agent.load(private_checkpoint);agent.eval()
    env=make_env_v421(use_warp=True,num_envs=cfg.episodes,obs_dim=91,cont_dim=5,
        disc_dim=8,horizon=cfg.horizon,device=device,seed=cfg.seed_base,
        reward_mode='auto',strict_host_checks=False,contact_rule=cfg.contact_rule)
    original_launch=env.world._launch;rule=None;probe=None
    try:
        identity=restore_bank_snapshot(env,snapshot)
        del snapshot
        if variant=='v422_no_route':rule=NoRouteWorldV422(env.world)
        network_contract=dict(rule.contract) if rule else dict(version='V421_LOCKED_NETWORK')
        probe=V419EvalProbe(env)
        oracle=evaluate_vectorized(agent,env,horizon=cfg.horizon,seed=cfg.seed_base,
            eval_tail_silent_steps=0)
        if oracle['eval_overflow']!=0:raise RuntimeError('MAC overflow invalidates comparison')
        metrics=probe.result()
        for i,row in enumerate(metrics['episode_records']):
            row.update(eval_seed=identity['case_seeds'][i],map_sha256=identity['case_map_sha256'][i])
        result=dict(status='COMPLETE',schema=cfg.schema,config=asdict(cfg),variant=variant,
            actor_checkpoint_sha256=checkpoint_sha256,
            actor_config=asdict(model_cfg),case_identity=identity,network_contract=network_contract,
            oracle=oracle,metrics=metrics,test1000_performed=False)
        atomic(folder/'RESULT.json',result)
        return result
    finally:
        if probe is not None:probe.close()
        if rule is not None:rule.close()
        env.world._launch=original_launch
        env._closed_contact_rule_v421.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,action='append',required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/experiments/v422_no_route.yaml')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--variant',choices=VARIANTS,help=argparse.SUPPRESS)
    args=p.parse_args(argv)
    cfg=NoRouteStudyConfigV422.from_yaml(args.config)
    from scripts.maintenance.verify_scenario_lock_v422 import check
    if check(ROOT):raise ValueError('V422 scenario/source lock is invalid')
    if args.variant:
        if len(args.checkpoint)!=1:raise ValueError('A child requires one checkpoint')
        run_case(args.checkpoint[0],args.output,cfg,args.variant,args.device)
        return 0
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):raise FileExistsError('Choose an empty comparison output')
    config_snapshot,config_sha256=freeze_config(cfg,args.output)
    paths=[x.resolve() for x in args.checkpoint]
    if len(paths)!=len(set(paths)):raise ValueError('Duplicate policy input')
    policy_dir=args.output/'frozen_policies';policy_dir.mkdir()
    snapshots=[];policy_rows=[]
    for index,path in enumerate(paths):
        frozen=policy_dir/f'policy_{index:03}.pt'
        digest=freeze_checkpoint(path,frozen)
        snapshots.append(frozen)
        policy_rows.append(dict(path=str(path),snapshot=str(frozen),sha256=digest))
    protocol=dict(config=asdict(cfg),config_sha256=config_sha256,config_snapshot=config_snapshot.name,
        variants=list(VARIANTS),checkpoints=policy_rows,
        purpose='Same frozen actor, same initial maps; only no-route MAC rule differs',
        test1000_performed=False,training_performed=False)
    atomic(args.output/'PROTOCOL.json',protocol)
    atomic(args.output/'BANK_IDENTITY.json',bank(cfg,args.output/'case_bank',args.device)['identity'])
    results=[]
    for index,checkpoint in enumerate(snapshots):
        paired=[]
        for variant in VARIANTS:
            name=f'policy_{index:03}_{variant}'
            check_config(config_snapshot,config_sha256)
            command=[sys.executable,str(Path(__file__).resolve()),'--checkpoint',str(checkpoint),
                '--config',str(config_snapshot),'--output',str(args.output/name),
                '--device',args.device,'--variant',variant]
            with (args.output/(name+'.log')).open('w') as log:
                code=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
            if code:
                atomic(args.output/'STATUS.json',dict(status='FAILED',case=name,exit_code=code))
                raise RuntimeError('Comparison failed; retained log: '+name)
            check_config(config_snapshot,config_sha256)
            row=json.loads((args.output/name/'RESULT.json').read_text())
            validate_network_result(row,cfg)
            if row['actor_checkpoint_sha256']!=policy_rows[index]['sha256']:
                raise RuntimeError('Policy bytes differ from frozen protocol input')
            if paired and (row['case_identity']!=paired[0]['case_identity'] or
                    row['actor_checkpoint_sha256']!=paired[0]['actor_checkpoint_sha256']):
                raise RuntimeError('Unpaired policy/map comparison')
            paired.append(row);results.append(row)
            atomic(args.output/'RESULTS.json',dict(protocol=protocol,results=results))
            print(json.dumps(dict(case=name,status='COMPLETE')),flush=True)
    atomic(args.output/'STATUS.json',dict(status='COMPLETE',paired=True,
        test1000_performed=False,training_performed=False,convergence_claim=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
