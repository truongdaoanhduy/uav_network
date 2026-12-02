#!/usr/bin/env python3
"""V228 read-only paired GPU bounded probes. Frozen algorithm/scenario SHA; no edits."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path('/workspace/uav_v227_tanh_diagnosis_20261203')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
ALGO_SHA='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
SCENE_SHA='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--mode',choices=('raw','reference_center','semantic_centered','map_affine','semantic_minmax','preg'),required=True)
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--envs',type=int,choices=(256,512,1024),default=1024)
 a=p.parse_args()
 assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')==ALGO_SHA
 assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')==SCENE_SHA
 if a.out.exists():raise FileExistsError(a.out)
 a.out.mkdir(parents=True)
 cmd,meta=plan_command(algorithm='matd3',mode=('raw' if a.mode=='preg' else a.mode),output_dir=a.out,steps=1000,actor_lr=.0003,policy_delay=2)
 cmd[1]='/workspace/v228_gpu8_preg_ackermann_entrypoint.py'
 if a.mode=='preg': cmd.append('--v213-matd3-pre-tanh-reg')
 def setarg(flag,value):
  assert flag in cmd,flag
  cmd[cmd.index(flag)+1]=str(value)
 if a.envs!=1024:
  setarg('--envs',a.envs)
  setarg('--learning-starts',a.envs*128)
  setarg('--uniform-warmup-transitions',a.envs*128)
 setarg('--replay-capacity',65536)
 assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_fp32'
 assert cmd[cmd.index('--batch-size')+1]=='2048' and cmd[cmd.index('--updates-per-step')+1]=='4'
 assert cmd[cmd.index('--fp32-matmul-precision')+1]=='highest'
 assert cmd[cmd.index('--learner-device')+1]=='cuda:0'
 assert cmd[cmd.index('--world-device')+1]=='cuda:0'
 env=dict(os.environ, WANDB_MODE='disabled', V214_LOG_DIR=str(a.out),V228_MODE=a.mode,UAV_V215_DISK_MODE='0',UAV_V215_DISK_PENALTY_WEIGHT='0',UAV_V218_ACCEL_MODE='0',
 PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'))
 record=dict(kind='bounded_1000_steps_256_completed_episodes_not_full20k',mode=a.mode,envs=a.envs,seed=44,E=a.envs,B=2048,U=4,policy_delay=2,torch_fp32=True,capacity=65536,experimental_pre_tanh_regularization_1e3=True,not_vanilla=True,learner_sha256=ALGO_SHA,scenario_sha256=SCENE_SHA,cmd=cmd)
 (a.out/'exact_run_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
 t0=time.monotonic()
 with (a.out/'console.log').open('w') as fh:
  rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=fh,stderr=subprocess.STDOUT).returncode
 record['worker_exit_code']=rc
 record['seconds']=round(time.monotonic()-t0,2)
 if (a.out/'bounded_result.json').exists():
  s=json.loads((a.out/'bounded_result.json').read_text())
  record['bounded_summary']={k:s.get(k) for k in ('error','world_steps','updates','training_episodes_completed','v183_replay_backend','v211_observation_transform','true_transition_count')}
 else:record['console_last_8000']=(a.out/'console.log').read_text()[-8000:]
 (a.out/'v228_result.json').write_text(json.dumps(record,indent=2)+'\n')
 print('V228_GPU_RESULT',json.dumps({k:v for k,v in record.items() if k!='cmd'}),flush=True)
 if 'bounded_summary' not in record or rc not in (0,1): raise SystemExit(2)
if __name__=='__main__':main()
