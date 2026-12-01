"""Bounded REAL Warp V157 -> FP32 GPU replay -> vanilla learner smoke.

This is NOT Train11k/20k evidence and overrides warmup only for the smoke.
"""
from __future__ import annotations
import argparse,json,os,subprocess,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.v176_deferred_launch import parse_args,plan


def main():
 p=argparse.ArgumentParser()
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--steps',type=int,default=18)
 p.add_argument('--timeout',type=int,default=120)
 a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=True)
 summary=[]
 for algo in ('matd3','masac'):
  for sharing in (False,True):
   label=f'{algo}_{"shared" if sharing else "independent"}'
   folder=a.out/label
   folder.mkdir(parents=True,exist_ok=True)
   opts=['--algorithm',algo,'--gpu-mode','single','--v197-vast-1gpu',
         '--v196-fast-t4-profile','--v196-batched-critics','--v200-flex-baseline',
         '--v200-replay-capacity','262144','--v200-updates-per-step','4',
         '--v200-snapshot-stride','500','--episodes','11000',
         '--envs','256','--batch-size','1024','--replay-backend','cuda_compact_fp32',
         '--fp32-matmul-precision','highest']
   opts+=['--parameter-sharing'] if sharing else ['--v199-independent-bmm']
   args=parse_args(opts)
   proposal=plan(args,algo,folder,label)
   cmd=proposal['training_command']
   for key,value in [('--learning-starts','1024'),('--uniform-warmup-transitions','1024')]:
    if key in cmd:
     i=cmd.index(key);cmd[i+1]=value
   cmd+=['--steps',str(a.steps)]
   (folder/'smoke_command.json').write_text(json.dumps(cmd,indent=2))
   env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'research/zhang_xue/src'),WANDB_MODE='disabled')
   start=time.perf_counter()
   try:
    run=subprocess.run(cmd,cwd=ROOT,env=env,timeout=a.timeout,text=True,
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    code=run.returncode;raw=run.stdout
   except subprocess.TimeoutExpired as exc:
    code=124;raw=str(exc.stdout or b'')
   elapsed=time.perf_counter()-start
   (folder/'smoke_run_stdout.log').write_text(raw)
   row={'label':label,'returncode':code,'wall_sec':elapsed,'steps_requested':a.steps,
        'smoke_only':True,'plan':str(folder/'smoke_command.json'),
        'log':str(folder/'smoke_run_stdout.log')}
   if (folder/'result.json').exists():
    try:
     x=json.loads((folder/'result.json').read_text());row.update(
         world_steps=x.get('world_steps'),num_updates=x.get('updates'),
         completed_training_episodes=x.get('training_episodes_completed'),
         replay_dtype=x.get('v196_replay_dtype'),gpu_peak=x.get('v174_resource_gpu_peak_mib'))
    except Exception:pass
   summary.append(row)
   print(json.dumps(row),flush=True)
   if code and 'Traceback' in raw:print('ERROR_TAIL',raw[-1700:],flush=True)
 (a.out/'four_way_fp32_smoke_results.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':main()
