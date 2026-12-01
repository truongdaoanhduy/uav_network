"""Evaluate a single immutable MATD3 actor at exactly the same 100 heldout V157 worlds.

This script uses exact V176 evaluator, seed 144044; one Python process per
checkpoint to isolate Warp CUDA state. Strictly no Test1000, no model selection
on test; all 100 validation episodes must complete.
"""
from __future__ import annotations
import argparse,json,time,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.v176_deferred_eval import evaluate_one
from scripts.gpu.v208_run_job import check_source

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--checkpoint',required=True,type=Path)
 p.add_argument('--output',required=True,type=Path)
 p.add_argument('--seed',type=int,default=144044)
 p.add_argument('--algorithm',choices=('matd3','masac'),default='matd3')
 args=p.parse_args()
 if args.output.exists():raise FileExistsError('Refuse override '+str(args.output))
 if args.seed!=144044:raise ValueError('Paired V209 uses exact seed 144044')
 check_source()
 start=time.monotonic()
 data=evaluate_one(args.checkpoint,args.algorithm,seed=args.seed,episodes=100)
 out={'val100_completed':True,'checkpoint':str(args.checkpoint),'sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
      'eval_seed':args.seed,'episodes':100,'elapsed_sec':round(time.monotonic()-start,3),
      'metrics_mean':{name:value['mean'] for name,value in data['metrics'].items()},
      'v176_exact_full_evaluation':data}
 args.output.parent.mkdir(parents=True,exist_ok=True)
 args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(json.dumps({k:v for k,v in out.items() if k!='v176_exact_full_evaluation'},indent=2))
if __name__=='__main__':main()
