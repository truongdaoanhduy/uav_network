#!/usr/bin/env python3
"""Isolated V221 differential tests: alive mask and V213 original Ackermann pre-tanh L2.
Default original MATD3 control is obtained from V220/V215 and is NEVER edited.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,os,time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
from scripts.gpu.v206_actor_saturation_probe import evaluate
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--mode',choices=('control','actor_alive_mask','preg','small_ddpg','orthogonal_small','adam_eps001','adamw_wd01'),required=True)
 p.add_argument('--steps',choices=(240,1000),type=int,default=240)
 p.add_argument('--out',type=Path,required=True)
 args=p.parse_args()
 assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
 if args.out.exists():raise FileExistsError(args.out)
 args.out.mkdir(parents=True)
 cmd,meta=plan_command(algorithm='matd3',mode='raw',output_dir=args.out,
                       steps=args.steps,actor_lr=.0003,policy_delay=2)
 cmd[1]=str(ROOT/('scripts/gpu/v221_init_runner.py' if args.mode in ('small_ddpg','orthogonal_small') else 'scripts/gpu/v221_optimizer_runner.py' if args.mode in ('adam_eps001','adamw_wd01') else 'scripts/gpu/v221_runner.py'))
 if args.mode=='preg':cmd.append('--v213-matd3-pre-tanh-reg')
 env=os.environ.copy()
 env.update(V214_LOG_DIR=str(args.out),V221_MODE=args.mode,
    V221_EXPLICIT_PREG_FLAG='1' if args.mode=='preg' else '0',
    V221_INIT_VARIANT=args.mode if args.mode in ('small_ddpg','orthogonal_small') else 'none',
    V221_ACTOR_OPT=args.mode if args.mode in ('adam_eps001','adamw_wd01') else 'none',
    UAV_V218_ACCEL_MODE='0',UAV_V215_DISK_MODE='0',
    UAV_V215_DISK_PENALTY_WEIGHT='0',WANDB_MODE='disabled',
    PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'))
 assert cmd[cmd.index('--lr-schedule')+1]=='constant'
 assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_fp32'
 assert cmd[cmd.index('--fp32-matmul-precision')+1]=='highest'
 assert cmd[cmd.index('--scenario')+1].endswith('scenario_v157_ds_only_1km_step1000.yaml')
 assert cmd[cmd.index('--updates-per-step')+1]=='4'
 assert cmd[cmd.index('--batch-size')+1]=='2048'
 (args.out/'V221_EXACT_COMMAND.json').write_text(json.dumps(dict(cmd=cmd,
   intervention=args.mode,source_unchanged=True,lr=.0003,delay=2,train_seed=44),indent=2)+'\n')
 begin=time.monotonic()
 with (args.out/'console.log').open('w') as f:
  rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 status=json.loads((args.out/'bounded_result.json').read_text())
 assert rc==1 and status['world_steps']==args.steps and status['updates']==4*(args.steps-127),status
 assert status['error'].startswith('Training episode goal unmet by max vector steps:')
 assert status['v183_replay_backend']=='cuda_compact_fp32'
 probes={str(t):evaluate(checkpoint=args.out/f'actors/actor_step{t:08d}.pt',algorithm='matd3') for t in ((0,100,200) if args.steps==240 else (0,200,1000))}
 alive=[json.loads(s) for s in (args.out/'v221_actor_alive_diagnostic.jsonl').read_text().splitlines()] if (args.out/'v221_actor_alive_diagnostic.jsonl').exists() else []
 data=dict(mode=args.mode,steps=args.steps,updates=status['updates'],train_seed=44,
           F32=True,lr=.0003,policy_delay=2,original_scenario=True,
           train_completed_episodes=status['training_episodes_completed'],
           intervention_is_not_vanilla=args.mode!='control',
           actor_saturation={t:p['action_abs_gt_099'] for t,p in probes.items()},
           actor_z={t:p['pretanh_abs_mean'] for t,p in probes.items()},
           alive_snapshots=alive,elapsed=round(time.monotonic()-begin,1))
 (args.out/'V221_VERIFIED.json').write_text(json.dumps(data,indent=2)+'\n')
 print('V221_PASS',args.mode,'steps',args.steps,'sat',data['actor_saturation'],
       'dead_rows',[q['dead_rows'] for q in alive],flush=True)
if __name__=='__main__':main()
