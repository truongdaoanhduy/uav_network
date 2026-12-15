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

METRICS = {
    'mean_episode_return':'val150/episode_return',
    'mean_gcs_true_targets':'val150/gcs_true_targets',
    'mean_gcs_uncertainty_sum':'val150/gcs_uncertainty_sum',
    'mean_safety_uav_step_events':'val150/safety_uav_step_events',
    'gcs_matured_pdr_pct':'val150/gcs_matured_pdr_pct',
    'gcs_e2e_delay_ms':'val150/gcs_e2e_delay_ms',
}


def plot_rows(bank_dir:Path,eval_dir:Path,*,episodes:int=100)->list[dict]:
    bank=read_bank(bank_dir,verify_files=True,require_complete=True)
    if bank.get('stride')!=150:
        raise ValueError('W&B convergence plotting is locked to Actor150 snapshots')
    rows=_read_completed_validation(Path(eval_dir)/'validation_snapshots.jsonl',
                                    bank,episodes=episodes)
    if len(rows)!=len(bank['snapshots']):
        raise ValueError('Missing Actor150 Val100 snapshots: refusing partial convergence plot')
    output=[]
    for item in rows:
        point={'train/vector_step':int(item['vector_step'])}
        for src,key in METRICS.items():
            v=item['metrics'][src]
            if v is not None:
                if isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v):
                    raise ValueError('Invalid plot-only validation scalar: '+src)
                point[key]=float(v)
        output.append(point)
    return output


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
                          'first_step':points[0]['train/vector_step'],
                          'last_step':points[-1]['train/vector_step'],
                          'six_metric_series':list(METRICS.values()),
                          'top20_excluded':True,
                          'raw_jsonl_artifacts_uploaded':False},indent=2))
        return 0
    import wandb  # Optional dependency: import only when explicitly uploading.
    run=wandb.init(project=args.project,entity=args.entity,
                   name=args.run_name or f'v419-actor150-val100-seed44',
                   job_type='validation_plots_only',
                   save_code=False,
                   settings=wandb.Settings(console='off',disable_code=True,
                       disable_git=True,disable_job_creation=True,
                       x_disable_stats=True))
    try:
        for point in points:
            run.log(point,step=int(point['train/vector_step']))
    finally:
        run.finish()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
