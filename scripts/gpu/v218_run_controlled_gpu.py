#!/usr/bin/env python3
"""Pure vanilla MATD3/MASAC on opt-in V218 ENV ONLY; bounded FP32, matched configuration."""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
from scripts.gpu.v206_actor_saturation_probe import evaluate
def sh(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--algorithm',choices=('matd3','masac'),required=True)
 p.add_argument('--semantics',type=int,choices=(0,1,2),required=True)
 p.add_argument('--steps',type=int,choices=(240,1000),default=1000)
 p.add_argument('--out',type=Path,required=True)
 args=p.parse_args()
 assert sh(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert sh(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
 assert not args.out.exists()
 args.out.mkdir(parents=True)
 cmd,meta=plan_command(algorithm=args.algorithm,mode='raw',output_dir=args.out,
      steps=args.steps,actor_lr=.0003,policy_delay=2)
 cmd[1]=str(ROOT/'scripts/gpu/v214_observe_runner.py')
 for label,val in (('--lr-schedule','constant'),('--replay-backend','cuda_compact_fp32'),
                   ('--fp32-matmul-precision','highest'),('--updates-per-step','4'),
                   ('--batch-size','2048')):
  assert cmd[cmd.index(label)+1]==val,(label,cmd)
 env=dict(os.environ)
 env.update(WANDB_MODE='disabled',V214_LOG_DIR=str(args.out),
     UAV_V218_ACCEL_MODE=str(args.semantics),UAV_V215_DISK_MODE='0',
     UAV_V215_DISK_PENALTY_WEIGHT='0',UAV_V215_DISK_PENALTY_SQUARED='0',
     PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'))
 (args.out/'worker_command.json').write_text(json.dumps(dict(command=cmd,meta=meta,
     intended_env_vars={x:env[x] for x in ('UAV_V218_ACCEL_MODE','UAV_V215_DISK_MODE','UAV_V215_DISK_PENALTY_WEIGHT')},
     SHA256_original_algo=sh(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'),
     SHA256_frozen_V157=sh(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')),indent=2)+'\n')
 start=time.monotonic()
 with (args.out/'console.log').open('w') as f:
  rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 if not (args.out/'bounded_result.json').is_file():
  raise RuntimeError(f'no bounded_result rc={rc}; tail '+(args.out/'console.log').read_text()[-2000:])
 result=json.loads((args.out/'bounded_result.json').read_text())
 completed=int(result['training_episodes_completed'])
 assert rc==1,rc
 assert result['error']==f'Training episode goal unmet by max vector steps: {completed}/20000',result
 assert (completed >= 1024 if args.steps==1000 else 0 <= completed < 1024),result
 assert result['world_steps']==args.steps,result
 assert result['v183_replay_backend']=='cuda_compact_fp32',result
 assert (args.out/'critic_action_gradient.jsonl').is_file()
 probes={}
 for t in (200,1000):
  if t>args.steps:continue
  checkpoint=args.out/f'actors/actor_step{t:08d}.pt'
  assert checkpoint.exists(),checkpoint
  probes[str(t)]=evaluate(checkpoint=checkpoint,algorithm=args.algorithm)
 summary=dict(algorithm=args.algorithm,semantics=args.semantics,steps=args.steps,
    original_actor_critic_unchanged=True,lr_actor=.0003,lr_critic=.0003,
    matd3_policy_delay=2 if args.algorithm=='matd3' else None,
    FP32=True,real_gpu=True,batch_size=2048,worlds=1024,
    updates_per_step=4,training_seed=44,train_episodes=completed,
    full20k=False,updates=result['updates'],probe=probes,
    elapsed_s=round(time.monotonic()-start,2))
 (args.out/'V218_TRAINING_VERIFIED.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('V218_FP32_VANILLA_GPU_GATE_PASS',json.dumps(summary,default=str),flush=True)
if __name__=="__main__":main()
