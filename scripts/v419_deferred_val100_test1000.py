#!/usr/bin/env python3
"""V419 DEFERRED Actor150(plot) + Top20(selection) -> Val100 -> Test1000.

Nothing is trained in this process. Each actor-only checkpoint is evaluated
with identical validation seed/world bank. Only the best validation Actor is
evaluated once on a distinct, predeclared test seed bank. No test-driven
model selection, optimizer/replay use, or mutations to the Warp scenario.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path
from uuid import uuid4

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src')]

from baselines_clean.policy_contact_v421 import verify_policy_contact
from baselines_clean.v419_actor_bank import read_bank,sha256_file,_atomic_json
from baselines_clean.v419_top20_training import read_top20
from baselines_clean.evaluation_seed_bank_v420 import seed_bank_id,validate_seed_bank
from baselines_clean.journal_v420 import read_jsonl_lines,append_records
from scripts.eval_pool4000.coordinator import (pool_enabled,test_batch_envs,heldout_device,
    evaluate_validation_pool,evaluation_source_digest)

VAL_SEED=1_000_000_044
TEST_SEED=2_000_000_044


def _finite_val(val, name:str)->float:
    if isinstance(val,bool) or not isinstance(val,(int,float)) or not math.isfinite(float(val)):
        raise ValueError(f'Invalid non-finite validation metric: {name}')
    return float(val)

def rank_validation(record:dict)->tuple:
    """Predeclared return-first fair rank; no held-out data touches ranking."""
    step=record.get('vector_step')
    if type(step) is not int or step<0:raise ValueError('Invalid validation vector_step')
    m=record['metrics']; pdr=m.get('gcs_matured_pdr_pct'); delay=m.get('gcs_e2e_delay_ms')
    return (_finite_val(m['mean_episode_return'],'mean_episode_return'),
            _finite_val(m['mean_gcs_true_targets'],'mean_gcs_true_targets'),
            -_finite_val(m['mean_safety_uav_step_events'],'mean_safety_uav_step_events'),
            -_finite_val(m['mean_gcs_false_positive_cells'],'mean_gcs_false_positive_cells'),
            -_finite_val(m['mean_gcs_uncertainty_sum'],'mean_gcs_uncertainty_sum'),
            _finite_val(pdr,'gcs_matured_pdr_pct') if pdr is not None else -1.0,
            -_finite_val(delay,'gcs_e2e_delay_ms') if delay is not None else float('-inf'),-step)


def combine_chunks(chunks:list[dict])->dict:
    from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
    records=[]
    for ch in chunks:
        for original in ch['metrics']['episode_records']:
            row=dict(original)
            row['eval_case_id']=len(records)
            row['eval_chunk_seed']=ch['seed']
            records.append(row)
    result=summarize_episode_rows(records)
    return result


def _source_check(bank:dict):
    from baselines_clean.unified_e2e_common_v414 import _baseline_source_digest
    actual=_baseline_source_digest()
    if bank['source_digest']!=actual:
        raise ValueError('Actor snapshots trained with different source digest; refuse evaluation')
    if bank.get('seed')!=44 or bank['stride']!=150:
        raise ValueError('Production Val100/Test1000 expects training seed44 and Actor snapshot stride150')
    if bank['horizon']!=1000 or bank['obs_dim']!=91 or bank['cont_dim']!=5 or bank['disc_dim']!=8:
        raise ValueError('Not a frozen V419 production 1000-step/91D/5+8 Actor150 bank')


def _eval_snapshot(*, bank:dict, snapshot:dict, bank_dir:Path,
                   device:str, eval_episodes:int, batch_envs:int,
                   base_seed:int,seed_protocol=None)->dict:
    import torch
    from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32,resolve_device
    from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
    from baselines_clean.training_runtime_v421 import make_training_env_v421 as _make_env
    from baselines_clean.unified_e2e_agents_v414 import build_agent
    from baselines_clean.v419_deferred_eval_metrics import V419EvalProbe
    if eval_episodes<=0 or batch_envs<=0 or base_seed<=0:
        raise ValueError('Invalid evaluation bank shape')
    configure_strict_fp32()
    d=resolve_device(device)
    if d.type=='cuda':
        torch.cuda.set_device(d)
    state=torch.load(str(bank_dir/snapshot['file']),map_location='cpu',weights_only=True)
    for k,expected in [('schema','V419_ACTOR_ONLY_1'),('algo',bank['algo']),
                       ('seed',44),('source_digest',bank['source_digest']),
                       ('vector_step',snapshot['vector_step']),('obs_dim',bank['obs_dim']),
                       ('cont_dim',bank['cont_dim']),('disc_dim',bank['disc_dim'])]:
        if state.get(k)!=expected:
            raise ValueError(f'Actor-only checkpoint metadata mismatch: {k}')
    if state.get('contact_rule','v420')!=bank.get('contact_rule','v420'):
        raise ValueError('Actor-only checkpoint contact rule mismatch')
    if float(state.get('pre_tanh_reg',0.))!=float(bank.get('pre_tanh_reg',0.)):
        raise ValueError('Actor-only checkpoint pre_tanh_reg mismatch')
    seen=0
    chunks=[]
    maps=[]
    from scripts.eval_pool4000.seeded_worlds_v421 import PROTOCOL,case_seeds,prepare_independent_seed_bank
    if seed_protocol not in (None,PROTOCOL):raise ValueError('Unknown evaluation seed protocol')
    while seen<eval_episodes:
        n=min(batch_envs,eval_episodes-seen)
        chunk_id=seen//batch_envs
        chunk_seed=base_seed+seen if seed_protocol==PROTOCOL else base_seed+10_000*chunk_id
        if chunk_seed>2**31-1:
            raise ValueError('Seed bank exceeds Warp int32 supported range')
        env=_make_env(use_warp=True,num_envs=n,obs_dim=bank['obs_dim'],
                      cont_dim=bank['cont_dim'],disc_dim=bank['disc_dim'],
                      horizon=bank['horizon'],device=d,seed=chunk_seed,
                      reward_mode='auto',strict_host_checks=False,contact_rule=bank.get('contact_rule','v420'))
        identity=None
        if seed_protocol==PROTOCOL:
            reference=_make_env(use_warp=True,num_envs=1,obs_dim=bank['obs_dim'],
                cont_dim=bank['cont_dim'],disc_dim=bank['disc_dim'],horizon=bank['horizon'],
                device=d,seed=chunk_seed,reward_mode='auto',strict_host_checks=False,contact_rule=bank.get('contact_rule','v420'))
            identity=prepare_independent_seed_bank(env,reference,case_seeds(chunk_seed,n))
            maps.extend(identity['case_map_sha256'])
            del reference
        agent=build_agent(algo=bank['algo'],share_param=bank['share_param'],
                          num_agents=6,obs_dim=bank['obs_dim'],cont_dim=bank['cont_dim'],
                          disc_dim=bank['disc_dim'],device=d,seed=44,num_envs=n,
                          xy_geometry=bank['xy_geometry'],tau=bank['tau'],pre_tanh_reg=float(bank.get('pre_tanh_reg',0.)))
        agent.actor.load_state_dict(state['actor_state'],strict=True)
        agent.eval()
        inference_agent=agent
        probe_type=V419EvalProbe
        if seed_protocol==PROTOCOL:
            from scripts.eval_pool4000.probe_precision_v421 import PreciseEnergyEvalProbeV421
            probe_type=PreciseEnergyEvalProbeV421
            if d.type=='cuda':
                from scripts.eval_pool4000.canonical_inference_v421 import CanonicalEvalInferenceV421
                inference_agent=CanonicalEvalInferenceV421(agent,num_envs=n,episode_offset=seen)
        probe=probe_type(env)
        try:
            original=evaluate_vectorized(inference_agent,env,horizon=bank['horizon'],
                                          seed=chunk_seed,eval_tail_silent_steps=0)
            if original['eval_overflow']!=0:
                raise RuntimeError('MAC overflow during deferred validation/test')
            data=probe.result()
        finally:
            probe.close()
        if identity is not None:
            for i,row in enumerate(data['episode_records']):
                row.update(eval_seed=identity['case_seeds'][i],map_sha256=identity['case_map_sha256'][i])
        if data['completed_episodes']!=n:
            raise RuntimeError('Missing terminal evaluation episodes')
        if not math.isclose(data['mean_episode_return'],original['eval_return_mean'],
                            abs_tol=1e-2,rel_tol=5e-5):
            raise RuntimeError('Deferred return oracle differs from built-in eval')
        if not math.isclose(data['mean_gcs_true_targets']/15.0,
                            original['eval_coverage_mean'],abs_tol=1e-4):
            raise RuntimeError('Deferred GCS TP oracle differs from built-in eval')
        # Both evaluate same original cutoff PDR; matured results can be N/A.
        pdr=original['eval_matured_pdr_pct']
        measured=data['gcs_matured_pdr_pct']
        if (pdr is None)!=(measured is None) or (
            pdr is not None and not math.isclose(float(pdr),float(measured),abs_tol=1e-5)):
            raise RuntimeError('Deferred matured-PDR cohort mismatch with built-in eval')
        chunks.append(dict(seed=chunk_seed,worlds=n,metrics=data,
                           production_oracle={k:v for k,v in original.items()
                                              if not isinstance(v,str)}))
        seen+=n
    combined=combine_chunks(chunks)
    if combined['completed_episodes']!=eval_episodes:
        raise RuntimeError('Missing deferred evaluation worlds')
    result=dict(vector_step=int(snapshot['vector_step']),contact_rule=bank.get("contact_rule","v420"),
                actor_sha256=snapshot['sha256'],eval_seed_base=base_seed,
                requested_episodes=eval_episodes,paired_seed_bank=True,
                eval_batch_envs=batch_envs,seed_bank_id=seed_bank_id(base_seed,eval_episodes,batch_envs),
                deterministic=True,metrics=combined,evaluation_source_digest=evaluation_source_digest(),
                chunks=[dict(seed=c['seed'],worlds=c['worlds'],production_oracle=c['production_oracle']) for c in chunks])
    if seed_protocol==PROTOCOL:
        from scripts.eval_pool4000.seed_metadata_v421 import independent_metadata
        result.update(independent_metadata(base_seed,eval_episodes,maps))
        from scripts.eval_pool4000.probe_precision_v421 import numeric_protocol
        result['evaluation_numeric_protocol']=numeric_protocol(canonical=d.type=='cuda')
    return result


def _read_completed_validation(path:Path,manifest:dict,episodes:int=100,*,batch_envs:int|None=None,seed_protocol=None)->list[dict]:
    result=[]
    lines=read_jsonl_lines(path,repair_tail=batch_envs is not None)
    if len(lines)>len(manifest['snapshots']):
        raise ValueError('Validation journal longer than Actor bank')
    for i,line in enumerate(lines):
        row=json.loads(line)
        candidate=manifest['snapshots'][i]
        if (row['vector_step']!=candidate['vector_step'] or
            row['actor_sha256']!=candidate['sha256'] or
            row.get('eval_seed_base')!=VAL_SEED or
            row.get('requested_episodes')!=episodes or
            row.get('metrics',{}).get('completed_episodes')!=episodes or
            not row.get('deterministic') or not row.get('paired_seed_bank')):
            raise ValueError(f'Validation journal mismatch at snapshot #{i}')
        verify_policy_contact(row,manifest)
        _verify_aggregates(row,expected_count=episodes)
        validate_seed_bank(row,VAL_SEED,episodes,batch_envs=batch_envs)
        if (seed_protocol is not None or batch_envs is not None) and row.get('seed_protocol')!=seed_protocol:
            raise ValueError('Validation evaluation seed protocol changed')
        if (batch_envs is not None or 'evaluation_source_digest' in row) and (
                row.get('evaluation_source_digest')!=evaluation_source_digest()):
            raise ValueError('Validation journal evaluator implementation changed or missing')
        result.append(row)
    return result


def _verify_aggregates(row:dict,*,expected_count:int)->None:
    from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
    m=row.get('metrics')
    if not isinstance(m,dict) or not isinstance(m.get('episode_records'),list):
        raise ValueError('Deferred evaluation missing original per-world records')
    rows=m['episode_records']
    if len(rows)!=expected_count or [x.get('eval_case_id') for x in rows]!=list(range(expected_count)):
        raise ValueError('Deferred evaluation incomplete/duplicated world record indices')
    check=summarize_episode_rows(rows)
    for k,expected in check.items():
        if k=='episode_records':continue
        if k=='diagnostics':
            recorded=m.get(k,{})
            if not isinstance(recorded,dict) or set(recorded)!=set(expected) or any(
                (recorded[key] is not None if value is None else
                 isinstance(recorded[key],bool) or not isinstance(recorded[key],(float,int))
                 or not math.isfinite(float(recorded[key])) or not math.isfinite(float(value))
                 or not math.isclose(float(recorded[key]),float(value),
                 rel_tol=1e-8,abs_tol=1e-8)) for key,value in expected.items()):
                raise ValueError('Deferred diagnostic mismatch with raw world records')
            continue
        recorded=m.get(k)
        if expected is None:
            if recorded is not None:raise ValueError('N/A metric was replaced with a number: '+k)
        elif (isinstance(recorded,bool) or not isinstance(recorded,(int,float))
              or not math.isfinite(float(recorded)) or not math.isfinite(float(expected))
              or not math.isclose(float(recorded),float(expected),rel_tol=1e-8,abs_tol=1e-8)):
            raise ValueError('Deferred metric mismatch with raw world records: '+k)


def _append_jsonl(path:Path,row:dict)->None:
    append_records(path,[row])


def _execute_impl(args:argparse.Namespace,reporters,archivers)->dict:
    bank_dir=Path(args.bank_dir).expanduser().resolve()
    bank=read_bank(bank_dir,verify_files=True,require_complete=True)
    use_pool=pool_enabled(args)
    test_envs=test_batch_envs(args)
    test_device=heldout_device(args)
    if use_pool and args.eval_batch_envs!=100:
        raise ValueError('Pooled evaluation requires eval_batch_envs=100')
    if not args.allow_small_cpu_protocol:
        _source_check(bank)
        if args.validation_episodes!=100 or args.test_episodes!=1000:
            raise ValueError('V419 production protocol requires EXACT Val100/Test1000')
    else:
        if getattr(args,'wandb_online',False):
            raise ValueError('W&B 3-section publication requires REAL Val100/Test1000, not CPU smoke')
        if args.device!='cpu' or (args.validation_episodes>10 or args.test_episodes>10):
            raise ValueError('Small-protocol override is strictly CPU testing <=10 episodes')
    # Training-selected Top20 candidates are selection-only and NEVER fed to
    # W&B convergence plots. They receive the same paired Val100 before best
    # selection, using an entirely separate journal from Actor150 plot data.
    top_dir=bank_dir.parent/'top20_bank'
    top_manifest=read_top20(top_dir,verify_files=True,require_complete=True) if top_dir.exists() else None
    if top_manifest is not None:
        if top_manifest['actor_meta'] != {k:v for k,v in bank.items()
                                           if k not in ('snapshots','complete','final_step')}:
            raise ValueError('Top20 training actor architecture/seed/source mismatch')
        if top_manifest['final_step'] != bank['final_step']:
            raise ValueError('Top20 training bank final step differs from Actor150')
    plotted_steps={s['vector_step'] for s in bank['snapshots']}
    top_candidates=sorted((r for r in (top_manifest['candidates'] if top_manifest else [])
                           if r['vector_step'] not in plotted_steps),
                          key=lambda r:r['vector_step'])
    if args.eval_batch_envs<1 or args.eval_batch_envs>args.validation_episodes:
        raise ValueError('Evaluation batch size must be in [1, validation episodes]')
    out=Path(args.output_dir or bank_dir.parent/'deferred_val100_test1000').resolve()
    if args.dry_run:
        return dict(status='PLAN_ONLY',actor_snapshots=len(bank['snapshots']),
                    top20_training_candidates=len(top_manifest['candidates']) if top_manifest else 0,
                    extra_top20_validation_candidates=len(top_candidates),
                    plot_convergence_source='validation_snapshots.jsonl',
                    top20_selection_only_source='validation_top20_candidates.jsonl',
                    validation_episodes_each=args.validation_episodes,
                    total_validation_episodes=(len(bank['snapshots'])+len(top_candidates))*args.validation_episodes,
                    plot_only_validation_episodes=len(bank['snapshots'])*args.validation_episodes,
                    best_only_test_episodes=args.test_episodes,
                    seed_train=44,seed_val=VAL_SEED,seed_test=TEST_SEED,
                    output_dir=str(out),
                    evaluation_backend='pool4000' if use_pool else 'sequential',
                    allocated_eval_envs_per_gpu=4000 if use_pool else args.eval_batch_envs,
                    gpu_devices=getattr(args,'gpu_devices','auto') if use_pool else [args.device],
                    test_batch_envs=test_envs,
                    test_device=test_device,
                    explanation='Train stopped; validate every immutable snapshot; choose best; test once')
    out.mkdir(parents=True,exist_ok=True)
    if getattr(args,'compress_logs',False) or getattr(args,'hf_log_repo',None):
        from baselines_clean.log_archiver_v420 import LogArchiverV420
        archivers.append(LogArchiverV420(out,repo_id=getattr(args,'hf_log_repo',None),
            repo_visibility=getattr(args,'hf_log_visibility','private')))
    seed_protocol=getattr(args,'seed_protocol',None)
    journal=out/'validation_snapshots.jsonl'
    completed=_read_completed_validation(journal,bank,args.validation_episodes,batch_envs=args.eval_batch_envs,seed_protocol=seed_protocol)
    top_journal=out/'validation_top20_candidates.jsonl'
    top_done=_read_completed_validation(top_journal,{'snapshots':top_candidates,'contact_rule':bank.get('contact_rule','v420')},
                                        args.validation_episodes,batch_envs=args.eval_batch_envs,seed_protocol=seed_protocol)
    live_eval_reporter=None
    if getattr(args,'wandb_online',False):
        from baselines_clean.v419_wandb_three_sections import (
            ThreeSectionWandb,evaluation_points,
        )
        live_eval_reporter=ThreeSectionWandb(
            bank_dir.parent,project=args.wandb_project,entity=args.wandb_entity,
            algo=bank['algo'],seed=44,mode=args.wandb_mode)
        reporters.append(live_eval_reporter)
    try:
        # Resume-safe: publish only previous confirmed Actor150 Val100 records.
        if live_eval_reporter is not None:
            live_eval_reporter.emit_evaluation(evaluation_points(completed))
        pooled={}
        if use_pool:
            pending=[dict(snapshot=s,bank_dir=str(bank_dir),origin='actor150_plot')
                     for s in bank['snapshots'][len(completed):]]
            pending += [dict(snapshot=s,bank_dir=str(top_dir),origin='top20_selection_only')
                        for s in top_candidates[len(top_done):]]
            pooled=evaluate_validation_pool(bank=bank,jobs=pending,output_dir=out,
                                            gpu_spec=getattr(args,'gpu_devices','auto'),seed_protocol=seed_protocol)
        for snap in bank['snapshots'][len(completed):]:
            result=pooled[snap['sha256']] if use_pool else _eval_snapshot(bank=bank,snapshot=snap,bank_dir=bank_dir,
                                 device=args.device,eval_episodes=args.validation_episodes,
                                 batch_envs=args.eval_batch_envs,base_seed=VAL_SEED,seed_protocol=seed_protocol)
            _verify_aggregates(result,expected_count=args.validation_episodes)
            _append_jsonl(journal,result)
            for archive in archivers:archive.notify()
            completed.append(result)
            if live_eval_reporter is not None:
                live_eval_reporter.emit_evaluation(evaluation_points([result]))
            print(f'[VAL{args.validation_episodes}] actor_step={snap["vector_step"]} '
                  f'TP={result["metrics"]["mean_gcs_true_targets"]:.4f}/15 '
                  f'PDR={result["metrics"]["gcs_matured_pdr_pct"]}',flush=True)
    finally:
        pass  # Outer execute owns this reporter through best-only Test1000 sync.
    if len(completed)!=len(bank['snapshots']):
        raise RuntimeError('Deferred Actor150 validation incomplete')
    # Top20 is evaluated for MODEL SELECTION ONLY: this never gets appended to
    # validation_snapshots.jsonl (the sole convergence plot feed).
    for snap in top_candidates[len(top_done):]:
        result=pooled[snap['sha256']] if use_pool else _eval_snapshot(bank=bank,snapshot=snap,bank_dir=top_dir,
                              device=args.device,eval_episodes=args.validation_episodes,
                              batch_envs=args.eval_batch_envs,base_seed=VAL_SEED,seed_protocol=seed_protocol)
        _verify_aggregates(result,expected_count=args.validation_episodes)
        _append_jsonl(top_journal,result)
        for archive in archivers:archive.notify()
        top_done.append(result)
        print(f'[VAL{args.validation_episodes} TOP20 selection-only] '
              f'candidate_step={snap["vector_step"]} '
              f'TP={result["metrics"]["mean_gcs_true_targets"]:.4f}/15',flush=True)
    if len(top_done)!=len(top_candidates):
        raise RuntimeError('Deferred Top20 selection-only validation incomplete')
    eligible=[(result,snap,bank_dir,'actor150_plot')
              for result,snap in zip(completed,bank['snapshots'])]
    eligible.extend((result,snap,top_dir,'top20_selection_only')
                    for result,snap in zip(top_done,top_candidates))
    best,chosen,chosen_dir,origin=max(eligible,key=lambda candidate:rank_validation(candidate[0]))
    best_path=out/'best_validation.json'
    best_meta=dict(schema='V419_DEFERRED_BEST_1',
                   selection='lexicographic GCS TP, -GCS FP, -unsafe events, -GCS uncertainty, matured PDR, -E2E delay, return, earliest step',
                   best_actor_step=best['vector_step'],best_actor_sha256=chosen['sha256'],
                   best_actor_origin=origin,
                   validated_top20_extra_candidates=len(top_done),
                   validation_episodes=args.validation_episodes,
                   eval_batch_envs=args.eval_batch_envs,
                   validation_seed_bank_id=seed_bank_id(VAL_SEED,args.validation_episodes,args.eval_batch_envs),
                   val_seed=VAL_SEED,source_bank=str(bank_dir))
    if seed_protocol is not None:
        best_meta.update(seed_protocol=seed_protocol,validation_seed_bank_id=seed_bank_id(
            VAL_SEED,args.validation_episodes,args.eval_batch_envs,protocol=seed_protocol))
    if use_pool or seed_protocol is not None:
        best_meta.update(test_batch_envs=test_envs,evaluation_source_digest=evaluation_source_digest())
    if best_path.exists():
        if json.loads(best_path.read_text(encoding='utf8'))!=best_meta:
            raise ValueError('Best actor selection drift; refusing held-out test reuse')
    else:
        _atomic_json(best_path,best_meta)
    best_actor=out/'best_actor.pt'
    if not best_actor.exists():
        tmp=out/('best_actor.'+uuid4().hex+'.tmp')
        try:
            shutil.copyfile(chosen_dir/chosen['file'],tmp)
            os.replace(tmp,best_actor)
        finally:tmp.unlink(missing_ok=True)
    if sha256_file(best_actor)!=chosen['sha256']:
        raise RuntimeError('Selected best Actor SHA mismatch')
    test_path=out/'heldout_test.json'
    if test_path.exists():
        result=json.loads(test_path.read_text(encoding='utf8'))
        validate_seed_bank(result,TEST_SEED,args.test_episodes,batch_envs=test_envs)
        verify_policy_contact(result,bank)
        if result.get('evaluation_source_digest')!=evaluation_source_digest():
            raise ValueError('Held-out evaluator implementation changed or missing')
        if result.get('seed_protocol')!=seed_protocol:
            raise ValueError('Held-out evaluation seed protocol changed')
        if (result.get('actor_sha256')!=chosen['sha256']
            or result.get('eval_seed_base')!=TEST_SEED
            or result.get('requested_episodes')!=args.test_episodes):
            raise ValueError('Existing held-out result belongs to different selection')
    else:
        result=_eval_snapshot(bank=bank,snapshot=chosen,bank_dir=chosen_dir,
                              device=test_device,eval_episodes=args.test_episodes,
                              batch_envs=test_envs,base_seed=TEST_SEED,seed_protocol=seed_protocol)
        _atomic_json(test_path,result)
    _verify_aggregates(result,expected_count=args.test_episodes)
    if result['metrics']['completed_episodes']!=args.test_episodes:
        raise RuntimeError('Incomplete held-out evaluation')
    summary=dict(status='COMPLETE',contact_rule=bank.get('contact_rule','v420'),validation_snapshots=len(completed),
                 validation_episodes_per_snapshot=args.validation_episodes,
                 top20_training_candidates=len(top_manifest['candidates']) if top_manifest else 0,
                 extra_top20_validated_candidates=len(top_done),
                 wandb_convergence_plot_file='validation_snapshots.jsonl',
                 top20_selection_only_file='validation_top20_candidates.jsonl',
                 selected_actor_origin=origin,
                 selected_actor_step=chosen['vector_step'],
                 selected_actor_sha256=chosen['sha256'],
                 heldout_episodes=args.test_episodes,
                 heldout_test_performed_on_best_only=True,
                 test_selection_leakage=False,
                 train_seed=44,val_seed=VAL_SEED,test_seed=TEST_SEED,
                 eval_batch_envs=args.eval_batch_envs,
                 test_batch_envs=test_envs,
                 test_device=test_device,
                 evaluation_backend='pool4000' if use_pool else 'sequential',
                 validation_seed_bank_id=seed_bank_id(VAL_SEED,args.validation_episodes,args.eval_batch_envs,protocol=seed_protocol),
                 test_seed_bank_id=seed_bank_id(TEST_SEED,args.test_episodes,test_envs,protocol=seed_protocol),
                 output_dir=str(out),test_metrics={k:v for k,v in result['metrics'].items()
                                                 if k!='episode_records'})
    _atomic_json(out/'complete.json',summary)
    if getattr(args,'wandb_online',False):
        from scripts.v419_wandb_three_sections import sync
        _sync=sync(run_dir=bank_dir.parent,project=args.wandb_project,
                   entity=args.wandb_entity,mode=args.wandb_mode,phase='all',eval_dir=out,reporter=live_eval_reporter)
        summary['wandb_three_sections']=_sync
    return summary


def execute(args):
    if getattr(args,'hf_log_visibility','private')=='public' and not getattr(args,'hf_log_repo',None):
        raise ValueError('--hf-log-visibility public requires --hf-log-repo')
    reporters=[];archivers=[]
    try:return _execute_impl(args,reporters,archivers)
    finally:
        for reporter in reporters:reporter.close()
        for archive in archivers:archive.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,default=None)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--eval-batch-envs',type=int,default=100)
    p.add_argument('--eval-backend',choices=('auto','sequential','pool4000'),default='auto',
                   help='CUDA auto: 4000 envs/GPU, 40 Val100 cohorts. CPU: sequential.')
    from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
    p.add_argument('--seed-protocol',choices=(PROTOCOL,'legacy_v420'),default=PROTOCOL,
        help='Independent seed per episode; legacy_v420 reproduces the old batch-dependent bank.')
    p.add_argument('--gpu-devices',default='auto',help='Visible CUDA indices, e.g. 0,1; auto uses all.')
    p.add_argument('--validation-episodes',type=int,default=100)
    p.add_argument('--test-episodes',type=int,default=1000)
    p.add_argument('--compress-logs',action='store_true')
    p.add_argument('--hf-log-repo',default=None)
    p.add_argument('--hf-log-visibility',choices=('private','public'),default='private')
    p.add_argument('--wandb-online',action='store_true',help='Opt-in 3-section plot-only upload after Val100/Test1000.')
    p.add_argument('--wandb-project',default='uav-v419')
    p.add_argument('--wandb-entity',default=None)
    p.add_argument('--wandb-mode',choices=('online','offline'),default='online')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--allow-small-cpu-protocol',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args(argv)
    if args.seed_protocol=='legacy_v420':args.seed_protocol=None
    result=execute(args)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),flush=True)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
