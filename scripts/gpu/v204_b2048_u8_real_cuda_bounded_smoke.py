"""Bounded V157 Warp+FP32 replay+learner 4-way test at E1024 B2048 U8.

Runs R262144 for one RTX3060 (12GB) ONLY to check flow. This differs from
Kaggle R524288 operational plan. Early exit before 11k episodes is EXPECTED;
not a successful full training run. Does not use W&B/HF credentials.
"""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.v204_kaggle_fp32_e1024_b2048_u8 import build


def main():
 p=argparse.ArgumentParser()
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--steps',type=int,default=18)
 p.add_argument('--timeout',type=int,default=130)
 a=p.parse_args()
 if not 8<=a.steps<=40:raise ValueError('Bounded smoke requires 8..40 vector steps')
 a.out.mkdir(parents=True,exist_ok=True)
 jobs=build(11000,a.out)['runs']
 rows=[]
 for job in jobs:
  folder=a.out/job['label'];folder.mkdir(exist_ok=True)
  command=job['worker_command_from_actual_parser'].copy()
  # On 12GiB RTX3060: shrink replay for 12GB, keep EXACT requested E1024 B2048 U8.
  for key,new in [('--learner-device','cuda:0'),('--replay-capacity','262144'),
                  ('--learning-starts','4096')]:
   idx=command.index(key);command[idx+1]=new
  if '--uniform-warmup-transitions' in command:
   idx=command.index('--uniform-warmup-transitions');command[idx+1]='4096'
  command.extend(['--steps',str(a.steps)])
  for key,new in [('--deferred-actor-dir',str(folder/'actors')),
                  ('--save-checkpoint',str(folder/'model.pt')),
                  ('--output',str(folder/'result.json'))]:
   idx=command.index(key);command[idx+1]=new
  (folder/'exact_smoke_cli.json').write_text(json.dumps(command,indent=2)+'\n')
  env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'research/zhang_xue/src'),WANDB_MODE='disabled')
  start=time.perf_counter()
  try:
   run=subprocess.run(command,cwd=ROOT,env=env,text=True,capture_output=True,timeout=a.timeout)
   code=run.returncode;output=run.stdout+'\n'+run.stderr
  except subprocess.TimeoutExpired as exc:
   code=124;output=str(exc)
  elapsed=time.perf_counter()-start
  (folder/'stdout.log').write_text(output)
  row={'label':job['label'],'exit':code,'elapsed_s':round(elapsed,3),
       'early_exit_expected':True,'is_full_training_success':False}
  result_path=folder/'result.json'
  if result_path.is_file():
   x=json.loads(result_path.read_text())
   row.update(vector_steps=x.get('world_steps'),optimizer_updates=x.get('updates'),
              replay_dtype=x.get('v196_replay_dtype'),error=x.get('error'),
              overflow_checked_steps=x.get('overflow_checked_steps'),
              true_transition_count=x.get('true_transition_count'))
  row['bounded_dataflow_completed']=(row.get('vector_steps')==a.steps and
       row.get('optimizer_updates')==8*(a.steps-3) and row.get('overflow_checked_steps')==a.steps
       and row.get('replay_dtype')=='FP32 observation / FP32 sampled tensor' and
       code==1 and 'Training episode goal unmet' in str(row.get('error')))
  print('SMOKE',json.dumps(row),flush=True)
  rows.append(row)
  if not row['bounded_dataflow_completed']:
   print('RELEVANT_LOG_TAIL',output[-2000:],flush=True)
 (a.out/'four_way_b2048_e1024_smoke_summary.json').write_text(json.dumps(rows,indent=2)+'\n')
 if not all(z['bounded_dataflow_completed'] for z in rows):
  raise SystemExit('4-way bounded GPU dataflow did not complete as expected')
 print('FOUR_WAY_BOUNDED_GPU_DATAFLOW_PASS (NOT a full RL training PASS)',flush=True)

if __name__=='__main__':main()
