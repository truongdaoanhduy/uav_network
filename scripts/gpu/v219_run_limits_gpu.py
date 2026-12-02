#!/usr/bin/env python3
"""V219 bounded GPU limits-only ablation: exact V157 YAML preserved, options scenario-set."""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
from scripts.gpu.v206_actor_saturation_probe import evaluate
def sh(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--algorithm',choices=('matd3','masac'),default='matd3')
 p.add_argument('--vmax',type=float,choices=(5.,10.,15.),required=True)
 p.add_argument('--amax',type=float,choices=(2.5,5.,10.,15.),required=True)
 p.add_argument('--semantics',type=int,choices=(0,1),default=0)
 p.add_argument('--steps',type=int,choices=(240,1000),default=240)
 p.add_argument('--out',type=Path,required=True)
 args=p.parse_args()
 assert sh(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert sh(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
 if args.out.exists():raise FileExistsError(args.out)
 args.out.mkdir(parents=True)
 cmd,meta=plan_command(algorithm=args.algorithm,mode='raw',output_dir=args.out,
                      steps=args.steps,actor_lr=.0003,policy_delay=2)
 cmd[1]=str(ROOT/'scripts/gpu/v214_observe_runner.py')
 scenario=ROOT/'research/zhang_xue/configs'/f'scenario_v219_v{int(args.vmax)}_a{format(args.amax, "g").replace(".","p")}.yaml'
 assert scenario.is_file(),scenario
 assert '--scenario' in cmd,cmd
 cmd[cmd.index('--scenario')+1]=str(scenario)
 for name,value in [('--lr-schedule','constant'),('--replay-backend','cuda_compact_fp32'),
                    ('--fp32-matmul-precision','highest'),('--updates-per-step','4'),
                    ('--batch-size','2048')]:
  assert cmd[cmd.index(name)+1]==value,(name,cmd)
 env=os.environ.copy()
 env.update(WANDB_MODE='disabled',V214_LOG_DIR=str(args.out),
     UAV_V218_ACCEL_MODE=str(args.semantics),UAV_V215_DISK_MODE='0',
     UAV_V215_DISK_PENALTY_WEIGHT='0',
     PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'))
 (args.out/'worker_command.json').write_text(json.dumps(dict(
     command=cmd,meta=meta,variable_params=dict(vmax=args.vmax,amax=args.amax,
     action_semantics=args.semantics),frozen_yaml_sha256=sh(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')),indent=2)+'\n')
 t=time.monotonic()
 with (args.out/'console.log').open('w') as f:
  rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 if not (args.out/'bounded_result.json').is_file():
  raise RuntimeError(f'No original worker report; rc={rc}, '+(args.out/'console.log').read_text()[-800:])
 d=json.loads((args.out/'bounded_result.json').read_text())
 assert rc==1,rc
 episodes=d['training_episodes_completed']
 assert d['error']==f'Training episode goal unmet by max vector steps: {episodes}/20000',d['error']
 assert d['world_steps']==args.steps and d['updates']==(452 if args.steps==240 else 3492),d
 for key,x in [('v_max_mps',args.vmax),('a_max_mps2',args.amax)]:
  assert abs(float(d['world_params'][key])-x)<1e-7,(key,d['world_params'][key],x)
 assert d['v183_replay_backend']=='cuda_compact_fp32'
 actor={}
 for k in (200,1000):
  if k>args.steps:continue
  file=args.out/f'actors/actor_step{k:08d}.pt'
  assert file.is_file()
  actor[str(k)]=evaluate(checkpoint=file,algorithm=args.algorithm)
 report=dict(algorithm=args.algorithm,semantics=args.semantics,vmax=args.vmax,
  amax=args.amax,seed=44,envs=1024,batch=2048,U=4,replay='cuda_compact_fp32',
  fullFP32=True,lr_actor=.0003,lr_critic=.0003,
  matd3_delay=2 if args.algorithm=='matd3' else None,
  completed_episodes=episodes,vector_steps=args.steps,learner_updates=d['updates'],
  experiment_MDP_differs_from_original=bool(args.vmax!=15 or args.amax!=5 or args.semantics),
  input_yaml_algorithm_frozen=True,probe=actor,
  elapsed_seconds=round(time.monotonic()-t,1))
 (args.out/'V219_VERIFIED.json').write_text(json.dumps(report,indent=2)+'\n')
 print('V219_FULL_FP32_GPU_LIMITS_PASS',json.dumps(dict(
  algorithm=args.algorithm,vmax=args.vmax,amax=args.amax,semantics=args.semantics,
  steps=args.steps,saturation={k:v['action_abs_gt_099'] for k,v in actor.items()},
  episode_count=episodes,elapsed_s=report['elapsed_seconds'])),flush=True)
if __name__=='__main__':main()
