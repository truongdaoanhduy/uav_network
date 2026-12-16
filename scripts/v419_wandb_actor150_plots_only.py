#!/usr/bin/env python3
"""Publish ONLY numeric Actor150 Val100 convergence plots to W&B (opt-in).

Never reads a Top20 bank or its validation journal. No console capture,
checkpoint/artifact upload, code capture, or raw JSONL upload. Uses the
existing 6 validation metrics, X=Actor snapshot VECTOR step.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from baselines_clean.v419_actor_bank import read_bank
from scripts.v419_deferred_val100_test1000 import _read_completed_validation
from baselines_clean.v419_wandb_three_sections import ThreeSectionWandb,evaluation_points,EVAL_KEYS

METRICS={source:'Evaluation/'+name for source,name in EVAL_KEYS.items()}


def plot_rows(bank_dir:Path,eval_dir:Path,*,episodes:int=100)->list[dict]:
    bank=read_bank(bank_dir,verify_files=True,require_complete=True)
    if bank.get('stride')!=150:
        raise ValueError('W&B convergence plotting is locked to Actor150 snapshots')
    rows=_read_completed_validation(Path(eval_dir)/'validation_snapshots.jsonl',
                                    bank,episodes=episodes)
    if len(rows)!=len(bank['snapshots']):
        raise ValueError('Missing Actor150 Val100 snapshots: refusing partial convergence plot')
    return evaluation_points(rows)



def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank-dir',type=Path,required=True)
    parser.add_argument('--eval-dir',type=Path,default=None)
    parser.add_argument('--project',default='uav-v419')
    parser.add_argument('--entity',default=None)
    parser.add_argument('--run-name',default=None)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    bd=args.bank_dir.expanduser().resolve()
    ed=args.eval_dir or bd.parent/'deferred_val100_test1000'
    points=plot_rows(bd,ed)
    if args.dry_run:
        print(json.dumps({'actor150_plot_points':len(points),
                          'first_step':points[0]['Evaluation/vector_step'],
                          'last_step':points[-1]['Evaluation/vector_step'],
                          'metric_series':list(METRICS.values()),
                          'top20_excluded':True,
                          'raw_jsonl_artifacts_uploaded':False},indent=2))
        return 0
    bank=read_bank(bd,verify_files=True,require_complete=True)
    reporter=ThreeSectionWandb(bd.parent,project=args.project,entity=args.entity,
        algo=bank['algo'],seed=44,name=args.run_name)
    try:reporter.emit_evaluation(points)
    finally:reporter.close()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
