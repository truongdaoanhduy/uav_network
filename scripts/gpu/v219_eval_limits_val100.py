#!/usr/bin/env python3
"""Val100 matched heldout scenario physics for V219 ablation; never use V157-only evaluator accidentally."""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v176_deferred_eval import CanonicalActorAdapter,validate_eval_result
from scripts.gpu.episode_metrics_v87 import evaluate_policy_heldout
from scripts.gpu import v173_canonical_baseline_launch as frozen
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--algorithm',choices=('matd3','masac'),default='matd3')
 p.add_argument('--vmax',type=float,choices=(5.,10.,15.),required=True)
 p.add_argument('--amax',type=float,choices=(2.5,5.,10.,15.),required=True)
 p.add_argument('--semantics',type=int,choices=(0,1),default=0)
 p.add_argument('--checkpoint',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 args=p.parse_args()
 assert args.checkpoint.is_file()
 if args.output.exists():raise FileExistsError(args.output)
 assert os.environ.get('UAV_V218_ACCEL_MODE','0')==str(args.semantics), 'Wrong physics environment variable'
 import warp as wp,torch
 wp.init()
 adapter=CanonicalActorAdapter(args.checkpoint,args.algorithm,'cuda:0')
 t=time.monotonic()
 try:
  scenario=ROOT/'research/zhang_xue/configs'/f'scenario_v219_v{int(args.vmax)}_a{format(args.amax, "g").replace(".","p")}.yaml'
  assert scenario.is_file(),scenario
  result=evaluate_policy_heldout(adapter,scenario,
      (),
      episodes=100,eval_seed=144044,horizon=1000,
      world_device='cuda:0',learner_device='cuda:0',
      strict_braking_terminate=False,include_local_ds_metrics=True)
  validate_eval_result(result,episodes=100,seed=144044,require_local_ds=True)
 finally:
  del adapter
  if torch.cuda.is_available():torch.cuda.empty_cache()
 summary=dict(algorithm=args.algorithm,vmax=args.vmax,amax=args.amax,
   semantics=args.semantics,checkpoint=str(args.checkpoint),
   checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
   train_seed=44,eval_seed=144044,eval_worlds=100,
   full_eval100=True,elapsed_seconds=round(time.monotonic()-t,1),
   physics_overrides=[f'v_max_mps={args.vmax:.1f}',f'a_max_mps2={args.amax:.1f}'],
   results={k:v['mean'] for k,v in result['metrics'].items()},raw_heldout=result)
 args.output.parent.mkdir(parents=True,exist_ok=True)
 args.output.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
 print('V219_MATCHED_VAL100_OK',json.dumps({k:summary['results'].get(k) for k in
  ('return','local_target_discovery_pct','gcs_delivery_pct','team_coverage_pct','safety_failed')}),flush=True)
if __name__=='__main__':main()
