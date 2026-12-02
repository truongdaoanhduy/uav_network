#!/usr/bin/env python3
"""V215 same-budget 1000 vector-step (=1024 complete UAV episodes) GPU test.

This deliberately does NOT claim 20,000 episodes. Keeps MATD3/MASAC pure
algorithm SHA and seed fixed. Environment is either legacy or one opt-in mode.
"""
from __future__ import annotations
import argparse,os,subprocess,json,time,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
from scripts.gpu.v206_actor_saturation_probe import evaluate

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--algorithm',choices=('matd3','masac'),required=True)
 p.add_argument('--out',required=True,type=Path)
 args=p.parse_args()
 assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
 if args.out.exists():raise FileExistsError(args.out)
 args.out.mkdir(parents=True)
 cmd,info=plan_command(algorithm=args.algorithm,mode='raw',output_dir=args.out,steps=1000,
                       actor_lr=.0003,policy_delay=2)
 cmd[1]=str(ROOT/'scripts/gpu/v214_observe_runner.py')
 assert cmd[cmd.index('--fp32-matmul-precision')+1]=='highest'
 assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_fp32'
 assert cmd[cmd.index('--updates-per-step')+1]=='4'
 assert cmd[cmd.index('--batch-size')+1]=='2048'
 env=dict(os.environ)
 env.update(WANDB_MODE='disabled',V214_LOG_DIR=str(args.out),
  PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'))
 (args.out/'worker_command.json').write_text(json.dumps({'command':cmd,'disk_mode':env.get('UAV_V215_DISK_MODE','0'),'disk_penalty_weight':env.get('UAV_V215_DISK_PENALTY_WEIGHT','0'), 'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()},indent=2)+'\n')
 start=time.monotonic()
 with (args.out/'console.log').open('w') as f:
  proc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
 result=json.loads((args.out/'bounded_result.json').read_text())
 assert proc.returncode==1,proc.returncode
 assert result['error']=='Training episode goal unmet by max vector steps: 1024/20000'
 assert result['world_steps']==1000 and result['overflow_checked_steps']==1000
 assert result['training_episodes_completed']==1024
 assert result['true_transition_count']==1024000
 assert result['v183_replay_backend']=='cuda_compact_fp32'
 probe={}
 for st in (200,1000):
  p=args.out/f'actors/actor_step{st:08d}.pt'
  assert p.is_file(),p
  probe[str(st)]=evaluate(checkpoint=p,algorithm=args.algorithm)
 assert (args.out/'critic_action_gradient.jsonl').is_file()
 assert (args.out/'world_shield_layers.jsonl').is_file()
 d={'algorithm':args.algorithm,'disk_mode':env.get('UAV_V215_DISK_MODE','0'),'disk_penalty_weight':env.get('UAV_V215_DISK_PENALTY_WEIGHT','0'),
    'full_training_completed':False,'gpu':True,'fp32':True,'lr_actor':.0003,'lr_critic':.0003,
    'matd3_delay':(2 if args.algorithm=='matd3' else None),'episode_horizon':1000,
    'train_episodes_completed':1024,'steps':1000,'updates':result['updates'],
    'duration_seconds':time.monotonic()-start,'actor_probes':probe,'val100_complete':False}
 (args.out/'V215_HORIZON1000_SUMMARY.json').write_text(json.dumps(d,indent=2)+'\n')
 print('V215_GPU_1000_VERIFIED',json.dumps({k:v for k,v in d.items() if k!='actor_probes'}),flush=True)
if __name__=='__main__':main()
