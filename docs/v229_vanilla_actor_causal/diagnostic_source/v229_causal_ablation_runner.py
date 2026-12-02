#!/usr/bin/env python3
"""V229 canonical ONLY bounded GPU pilot, one parameter per comparison.
Root V227 source untouched. Different run args are reported as hyperparameter
variation, never a correction to the original fixed baseline.
"""
import os,sys,json,hashlib,argparse,subprocess,time
from pathlib import Path
R=Path('/workspace/uav_v227_tanh_diagnosis_20261203')
sys.path[:0]=[str(R),str(R/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
SHA={'learner':'b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135','scenario':'8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--alg',choices=('matd3','masac'),required=True)
 p.add_argument('--actor-lr',type=float,default=0.0003)
 p.add_argument('--delay',type=int,default=2)
 p.add_argument('--u',type=int,choices=(1,2,4),default=4)
 p.add_argument('--steps',type=int,choices=(240,1000),default=240)
 p.add_argument('--out',required=True,type=Path)
 args=p.parse_args()
 if args.alg!='matd3':raise ValueError('V229 causal ablation is MATD3 only')
 if args.out.exists():raise FileExistsError(args.out)
 assert digest(R/'uav_network/algorithms/baselines/canonical_continuous.py')==SHA['learner']
 assert digest(R/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')==SHA['scenario']
 args.out.mkdir(parents=True)
 cmd,meta=plan_command(algorithm=args.alg,mode='raw',output_dir=args.out,
                       actor_lr=args.actor_lr,policy_delay=args.delay,steps=args.steps)
 cmd[1]='/workspace/v229_causal_ablation_entrypoint.py' if args.alg=='matd3' else '/workspace/v229_masac_actor_layerwise_entrypoint.py'
 def setarg(k,v):
  assert k in cmd,k
  cmd[cmd.index(k)+1]=str(v)
 setarg('--envs',256)
 setarg('--learning-starts',32768)
 if args.alg=='matd3':setarg('--uniform-warmup-transitions',32768)
 setarg('--replay-capacity',65536)
 setarg('--updates-per-step',args.u)
 assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_fp32'
 assert cmd[cmd.index('--batch-size')+1]=='2048'
 assert cmd[cmd.index('--fp32-matmul-precision')+1]=='highest'
 for k in ('--world-device','--learner-device'):assert cmd[cmd.index(k)+1]=='cuda:0'
 env=os.environ.copy()
 env.update(V229_ABLATION=os.environ['V229_ABLATION'],WANDB_MODE='disabled',V214_LOG_DIR=str(args.out),V228_MODE=f'{args.alg}_lr{args.actor_lr}_d{args.delay}_u{args.u}',
   UAV_V218_ACCEL_MODE='0',UAV_V215_DISK_MODE='0',UAV_V215_DISK_PENALTY_WEIGHT='0',
   PYTHONPATH=str(R)+os.pathsep+str(R/'research/zhang_xue/src'))
 meta.update(physical_vram_gb=8,envs=256,replay=65536,learning_starts=32768,seed=44,
             algorithm=args.alg,actor_lr=args.actor_lr,delay=args.delay,U=args.u,steps=args.steps,
             base_frozen_sha=SHA,sample_ratio=args.u*2048/256,causal_ablation=os.environ["V229_ABLATION"],non_vanilla_intervention=True,
             pure_vanilla_architecture_loss_optimizer=True,
             differences_from_v227=['env_count','replay_capacity','learning_starts','uniform_warmup_total_transitions','learning_horizon','updates_per_step' if args.u!=4 else '','actor_lr' if args.actor_lr!=3e-4 else '','policy_delay' if args.delay!=2 else ''])
 (args.out/'V229_CONFIG_MANIFEST.json').write_text(json.dumps(dict(cmd=cmd,meta=meta),indent=2)+'\n')
 t=time.monotonic()
 with (args.out/'console.log').open('w') as f:rc=subprocess.run(cmd,env=env,cwd=R,stdout=f,stderr=subprocess.STDOUT).returncode
 s=json.loads((args.out/'bounded_result.json').read_text()) if (args.out/'bounded_result.json').exists() else None
 result=dict(command_rc=rc,duration_seconds=round(time.monotonic()-t,2),status=s.get('status') if s else 'missing',
   world_steps=s.get('world_steps') if s else None,optimizer_updates=s.get('updates') if s else None,
   completed_episodes=s.get('training_episodes_completed') if s else None,
   error=s.get('error') if s else (args.out/'console.log').read_text()[-2500:],
   scenario_sha=SHA['scenario'],learner_sha=SHA['learner'],mode=meta)
 (args.out/'V229_RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
 print('V229_RESULT',json.dumps({k:v for k,v in result.items() if k!='mode'}),flush=True)
 if not s or s.get('world_steps')!=args.steps or rc not in (0,1) or s.get('v183_replay_backend')!='cuda_compact_fp32':raise SystemExit(2)
if __name__=='__main__':main()
