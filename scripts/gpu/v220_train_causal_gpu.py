#!/usr/bin/env python3
"""V220 causal learner ablation with original MATD3 environment/algorithm physically unchanged."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
from scripts.gpu.v206_actor_saturation_probe import evaluate
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
MODES=('control','reward_zero','terminal_one','critic_frozen','actor_frozen',
       'critic_action_blind','actor_sgd','critic_frozen_actor_sgd','critic_frozen_adam_eps001','masac_alpha_zero','masac_alpha_zero_critic_frozen')
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--mode',choices=MODES,required=True)
 p.add_argument('--algorithm',choices=('matd3','masac'),default='matd3')
 p.add_argument('--out',type=Path,required=True)
 args=p.parse_args()
 assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
 if args.out.exists():raise FileExistsError(args.out)
 args.out.mkdir(parents=True)
 if args.algorithm=='masac' and args.mode not in ('control','critic_frozen','masac_alpha_zero','masac_alpha_zero_critic_frozen'):
  raise ValueError('unsupported MASAC experiment')
 cmd,meta=plan_command(algorithm=args.algorithm,mode='raw',output_dir=args.out,
                       steps=240,actor_lr=.0003,policy_delay=2)
 cmd[1]=str(ROOT/'scripts/gpu/v220_intervention_runner.py')
 env=os.environ.copy()
 env.update(WANDB_MODE='disabled',V214_LOG_DIR=str(args.out),V220_INTERVENTION=args.mode,
     UAV_V218_ACCEL_MODE='0',UAV_V215_DISK_MODE='0',UAV_V215_DISK_PENALTY_WEIGHT='0',
     PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'))
 assert cmd[cmd.index('--scenario')+1].endswith('scenario_v157_ds_only_1km_step1000.yaml')
 assert cmd[cmd.index('--lr-schedule')+1]=='constant'
 assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_fp32'
 assert cmd[cmd.index('--fp32-matmul-precision')+1]=='highest'
 assert cmd[cmd.index('--updates-per-step')+1]=='4'
 assert cmd[cmd.index('--batch-size')+1]=='2048'
 (args.out/'EXACT_COMMAND_AND_INTERVENTION.json').write_text(json.dumps(dict(
  command=cmd,env_diff={k:env[k] for k in ('V220_INTERVENTION','UAV_V218_ACCEL_MODE','UAV_V215_DISK_MODE')},
  original_algo_sha=sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'),
  original_scenario_sha=sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'),
  run_is_pure_vanilla_only_when_control=args.mode=='control',
  causal_intervention_changes_training_objective=args.mode!='control'),indent=2)+'\n')
 start=time.monotonic()
 with (args.out/'console.log').open('w') as f:
  rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 f=args.out/'bounded_result.json'
 if not f.exists():raise RuntimeError('No result; rc='+str(rc)+', tail='+ (args.out/'console.log').read_text()[-2000:])
 status=json.loads(f.read_text())
 assert rc==1,rc
 assert status['world_steps']==240 and status['updates']==452,status
 assert status['error'].startswith('Training episode goal unmet by max vector steps:')
 assert (args.out/'critic_action_gradient.jsonl').is_file()
 stats={str(t):evaluate(checkpoint=args.out/f'actors/actor_step{t:08d}.pt',algorithm=args.algorithm) for t in (0,100,200)}
 gradient=[json.loads(x) for x in (args.out/'critic_action_gradient.jsonl').read_text().splitlines()]
 shield=[json.loads(x) for x in (args.out/'world_shield_layers.jsonl').read_text().splitlines()]
 trace=[json.loads(x) for x in (args.out/'v220_intervention_trace.jsonl').read_text().splitlines()] if (args.out/'v220_intervention_trace.jsonl').exists() else []
 out=dict(intervention=args.mode,algorithm=args.algorithm,seed=44,envs=1024,B=2048,U=4,fp32=True,
  policy_delay=2,learning_rate=.0003,initial_random_warmup_rows=131072,
  original_env_v157=True,safety_shield_preserved=True,
  actor_critic_source_unmodified=True,
  intervention_is_not_vanilla=args.mode!='control',steps=240,updates=452,
  probe={k:{a:x[a] for a in ('pretanh_abs_mean','action_abs_gt_099','tanh_derivative_mean')} for k,x in stats.items()},
  gradient={str(x['updates']):{k:x[k] for k in ('mean_abs_z','saturation_099','q1_outward_frac','tanh_jac_mean','dq1_da_abs_mean')} for x in gradient},
  shield={str(x['vector_step']):{k:x[k] for k in ('mean_action_radius','shield_intervention_fraction_1e3','world_reward_mean')} for x in shield},
  replay_sample_trace=trace,elapsed_seconds=round(time.monotonic()-start,3))
 (args.out/'V220_CAUSAL_RESULT.json').write_text(json.dumps(out,indent=2)+'\n')
 print('V220_PASS',args.mode,'T200SAT',out['probe']['200']['action_abs_gt_099'],'T200Z',out['probe']['200']['pretanh_abs_mean'],'UPDATES',452,'SECS',out['elapsed_seconds'])
if __name__=='__main__':main()
