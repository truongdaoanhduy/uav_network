#!/usr/bin/env python3
"""V419: synchronize THREE W&B chart sections from verified local records.

Training=completed-episode windows; Evaluation=Actor150 paired Val100 ONLY;
Test=one Best Actor Test1000 summary and six distributions. Top20 data is
never uploaded. All W&B history values are numeric scalars/histogram bins.
"""
from __future__ import annotations

import argparse
import json
import math
import numbers
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from baselines_clean.v419_wandb_three_sections import (
    ThreeSectionWandb,training_point,evaluation_points,build_test_payload,
)
from baselines_clean.network_metrics_v425 import (
    compute_derived_network_metrics,
    load_runtime_contract,
    resolve_initial_uncertainty,
    resolve_packet_ttl_ms,
    resolve_total_targets,
)
from baselines_clean.v419_actor_bank import read_bank
from baselines_clean.journal_v420 import read_jsonl_lines
from baselines_clean.compressed_journal_v420 import has_archives
from scripts.v419_deferred_val100_test1000 import _read_completed_validation


def local_phase_data(run_dir:Path, *,phase:str='all',eval_dir:Path|None=None)->dict:
    root=Path(run_dir)
    if phase not in ('all','training','evaluation','test'):
        raise ValueError('Unexpected W&B phase')
    requested=lambda p:phase in ('all',p)
    result=dict(training=[],evaluation=[],test=None,best=None)
    ed=Path(eval_dir).expanduser().resolve() if eval_dir is not None else root/'deferred_val100_test1000'
    contract=load_runtime_contract(root,ed)
    total_targets=resolve_total_targets(contract=contract)
    packet_ttl_ms=resolve_packet_ttl_ms(contract=contract)
    init_u=resolve_initial_uncertainty(contract=contract)
    wp_p=(contract.get('world_contract') or {}).get('params') if isinstance(contract,dict) and isinstance(contract.get('world_contract'),dict) else {}
    sc=contract.get('scenario_contract') if isinstance(contract,dict) and isinstance(contract.get('scenario_contract'),dict) else {}
    horizon=next((int(c) for c in (contract.get('horizon') if isinstance(contract,dict) else None,(wp_p or {}).get('horizon'),sc.get('horizon')) if c and not isinstance(c,bool) and int(c)>0),None)
    tp=root/'fig10_training_windows.jsonl'
    diagnostics=root/'training_diagnostics.jsonl'
    if requested('training'):
        previous=0
        have_diagnostics=diagnostics.exists() or has_archives(diagnostics)
        for line in read_jsonl_lines(diagnostics if have_diagnostics else tp):
            record=json.loads(line)
            if have_diagnostics:
                point=dict(record['point'])
                ext={k.removeprefix('Training/'):v for k,v in point.items() if isinstance(k,str) and k.startswith('Training/')}
                for dk,dv in compute_derived_network_metrics(
                    {},step_extra=ext,total_targets=total_targets,packet_ttl_ms=packet_ttl_ms,
                    initial_uncertainty=init_u,default_episode_length=(float(horizon) if horizon else None),
                ).items():
                    if isinstance(dv,bool) or not isinstance(dv,numbers.Real):
                        continue
                    try:
                        fv=float(dv)
                    except OverflowError:
                        continue
                    if math.isfinite(fv):
                        point['Training/'+dk]=fv
            else:
                point=training_point(
                    record,step=int(record['train_outer_step_end']),
                    total_targets=total_targets,packet_ttl_ms=packet_ttl_ms,
                    initial_uncertainty=init_u,horizon=horizon,
                )
            step=int(point['Training/vector_step'])
            if step<=previous:raise ValueError('Training plot windows not strictly ascending')
            previous=step
            result['training'].append(point)
    bp=root/'actor_bank'
    if requested('evaluation') and ((ed/'validation_snapshots.jsonl').exists()
                                    or has_archives(ed/'validation_snapshots.jsonl')):
        bank=read_bank(bp,verify_files=True,require_complete=True)
        if not isinstance(bank.get('stride'),int) or bank.get('stride')<=0:
            raise ValueError('Invalid Actor bank stride for Evaluation charts')
        rows=_read_completed_validation(ed/'validation_snapshots.jsonl',bank,episodes=100)
        if len(rows)!=len(bank['snapshots']):
            raise ValueError('All Actor150 Val100 snapshots must exist before plotting')
        result['evaluation']=evaluation_points(
            rows,total_targets=total_targets,packet_ttl_ms=packet_ttl_ms,
            initial_uncertainty=init_u,horizon=horizon,
        )
    if requested('test') and (ed/'complete.json').is_file():
        summary=json.loads((ed/'complete.json').read_text(encoding='utf8'))
        if (summary.get('status')!='COMPLETE' or summary.get('heldout_episodes')!=1000
                or summary.get('test_selection_leakage') is not False):
            raise ValueError('W&B Test requires complete, best-only heldout Test1000')
        best=json.loads((ed/'best_validation.json').read_text(encoding='utf8'))
        test=json.loads((ed/'heldout_test.json').read_text(encoding='utf8'))
        if (summary['selected_actor_step']!=best['best_actor_step'] or
                summary['selected_actor_sha256']!=best['best_actor_sha256'] or
                summary['selected_actor_sha256']!=test['actor_sha256']):
            raise ValueError('Validation winner / final test checkpoint SHA mismatch')
        result['test'],result['best']=test,best
    if phase=='training' and not result['training']:
        raise ValueError('Training plot windows unavailable')
    if phase=='evaluation' and not result['evaluation']:
        raise ValueError('Val100 Actor150 plots unavailable')
    if phase=='test' and result['test'] is None:
        raise ValueError('Best-only heldout Test1000 not available')
    return result


def sync(*,run_dir:Path,project:str,entity:str|None=None,name:str|None=None,
         phase:str='all',mode:str='online',dry_run:bool=False,
         algo:str|None=None,wandb_module=None,eval_dir:Path|None=None,reporter=None)->dict:
    root=Path(run_dir).expanduser().resolve()
    local=local_phase_data(root,phase=phase,eval_dir=eval_dir)
    counts={'training_points':len(local['training']),
            'evaluation_actor150_points':len(local['evaluation']),
            'test_best_only_available':local['test'] is not None,
            'top20_convergence_points':0,
            'sections':['Training','Evaluation','Test']}
    if dry_run:
        return {'status':'DRY_RUN',**counts}
    bank_file=root/'actor_bank/manifest.json'
    bank_meta=json.loads(bank_file.read_text(encoding='utf8')) if bank_file.is_file() else {}
    if algo is None:
        if not bank_meta:raise ValueError('Cannot infer algorithm without Actor bank')
        algo=bank_meta['algo']
    run_seed=int(bank_meta.get('seed',44))
    own_reporter=reporter is None
    if own_reporter:reporter=ThreeSectionWandb(root,project=project,entity=entity,
                                algo=algo,seed=run_seed,name=name,mode=mode,
                                wandb_module=wandb_module)
    try:
        training_uploaded=sum(reporter.emit_training(pt) for pt in local['training'])
        evaluation_uploaded=reporter.emit_evaluation(local['evaluation'])
        test_uploaded=False
        if local['test'] is not None:
            ed=Path(eval_dir).expanduser().resolve() if eval_dir is not None else root/'deferred_val100_test1000'
            contract=load_runtime_contract(root,ed)
            _wp_p=(contract.get('world_contract') or {}).get('params') if isinstance(contract,dict) and isinstance(contract.get('world_contract'),dict) else {}
            _sc=contract.get('scenario_contract') if isinstance(contract,dict) and isinstance(contract.get('scenario_contract'),dict) else {}
            _h=next((int(c) for c in (contract.get('horizon') if isinstance(contract,dict) else None,(_wp_p or {}).get('horizon'),_sc.get('horizon')) if c and not isinstance(c,bool) and int(c)>0),None)
            payload=build_test_payload(
                local['test'],local['best'],wandb_module=reporter.wandb,
                total_targets=resolve_total_targets(contract=contract),
                packet_ttl_ms=resolve_packet_ttl_ms(contract=contract),
                initial_uncertainty=resolve_initial_uncertainty(contract=contract),
                horizon=_h,
            )
            test_uploaded=reporter.emit_test(payload)
    finally:
        if own_reporter:reporter.close()
    delivered=(reporter.data['last_training_step']>=max((p['Training/vector_step'] for p in local['training']),default=-1)
               and reporter.data['last_evaluation_step']>=max((p['Evaluation/vector_step'] for p in local['evaluation']),default=-1)
               and (local['test'] is None or reporter.data['test_published']))
    # run.log() acceptance is not the success boundary: an SDK finish failure
    # or an open externally owned run still has unconfirmed remote delivery.
    finished=delivered and not reporter.data.get('delivery_pending',True)
    remote=finished and mode=='online'
    status=('SYNC_DONE' if remote else
            'OFFLINE_LOCAL_RETAINED' if finished else 'DELIVERY_PENDING')
    return {'status':status,'remote_delivery_confirmed':remote,
            'sdk_finish_confirmed':finished,**counts,
            'uploaded_training_points':training_uploaded+reporter.replayed_training_points,
            'uploaded_evaluation_points':evaluation_uploaded+reporter.replayed_evaluation_points,
            'uploaded_test_best':bool(test_uploaded),
            'run_id':reporter.data['run_id']}


def main(argv=None)->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--eval-dir',type=Path,default=None)
    p.add_argument('--project',default='uav-v419')
    p.add_argument('--entity',default=None)
    p.add_argument('--run-name',default=None)
    p.add_argument('--phase',choices=['all','training','evaluation','test'],default='all')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args(argv)
    result=sync(run_dir=args.run_dir,project=args.project,entity=args.entity,
                name=args.run_name,phase=args.phase,mode='offline' if args.offline else 'online',
                dry_run=args.dry_run,eval_dir=args.eval_dir)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
