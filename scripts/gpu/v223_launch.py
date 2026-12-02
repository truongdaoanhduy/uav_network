#!/usr/bin/env python3
"""Run V223 real RTX3060 with exact original V157, untouched MATD3/MASAC update.
Only shaping modifies replay reward target, NEVER original learner source or physics.
"""
import argparse,json,os,sys,hashlib,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(R),str(R/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
from scripts.gpu.v206_actor_saturation_probe import evaluate
A_SHA='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
S_SHA='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--algorithm',choices=('matd3','masac'),required=True)
 p.add_argument('--cost',choices=('none','command_l2','executed_accel_l2'),default='none')
 p.add_argument('--weight',type=float,default=0.)
 p.add_argument('--steps',type=int,choices=(240,1000),default=240)
 p.add_argument('--out',type=Path,required=True)
 a=p.parse_args()
 assert (a.cost=='none')==(a.weight==0),a
 assert sha(R/'uav_network/algorithms/baselines/canonical_continuous.py')==A_SHA
 assert sha(R/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')==S_SHA
 if a.out.exists():raise FileExistsError(a.out)
 a.out.mkdir(parents=True)
 cmd,cfg=plan_command(algorithm=a.algorithm,mode='raw',output_dir=a.out,steps=a.steps,
                       actor_lr=.0003,policy_delay=2)
 cmd[1]=str(R/'scripts/gpu/v223_intervention_runner.py')
 assert cmd[cmd.index('--lr-schedule')+1]=='constant'
 assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_fp32'
 assert cmd[cmd.index('--fp32-matmul-precision')+1]=='highest'
 assert cmd[cmd.index('--updates-per-step')+1]=='4'
 assert cmd[cmd.index('--batch-size')+1]=='2048'
 assert cmd[cmd.index('--seed')+1]=='44'
 assert cmd[cmd.index('--scenario')+1].endswith('scenario_v157_ds_only_1km_step1000.yaml')
 env=os.environ.copy()
 env.update(V214_LOG_DIR=str(a.out),V223_COST_KIND=a.cost,V223_COST_LAMBDA=str(a.weight),
     UAV_V218_ACCEL_MODE='0',UAV_V215_DISK_MODE='0',UAV_V215_DISK_PENALTY_WEIGHT='0',
     WANDB_MODE='disabled',PYTHONPATH=str(R)+os.pathsep+str(R/'research/zhang_xue/src'))
 (a.out/'EXACT_COMMAND_AND_HYPOTHESIS.json').write_text(json.dumps(dict(cmd=cmd,
    algorithm=a.algorithm,cost=a.cost,weight=a.weight,steps=a.steps,source_frozen_hash=A_SHA,
    yaml_frozen_hash=S_SHA,training_seed=44,FP32=True,modified_MDP=(a.cost!='none'),
    vanilla_learner=True,actor_lr=.0003,critic_lr=.0003,
    policy_delay=2 if a.algorithm=='matd3' else None),indent=2)+'\n')
 start=time.monotonic()
 with (a.out/'console.log').open('w') as f:
  rc=subprocess.run(cmd,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 result=json.loads((a.out/'bounded_result.json').read_text())
 assert rc==1 and result['world_steps']==a.steps and result['updates']==4*(a.steps-127),result
 assert result['v183_replay_backend']=='cuda_compact_fp32'
 assert result['error'].startswith('Training episode goal unmet by max vector steps:')
 vals={}
 for t in ((0,100,200) if a.steps==240 else (0,200,1000)):
  x=evaluate(checkpoint=a.out/f'actors/actor_step{t:08d}.pt',algorithm=a.algorithm)
  vals[str(t)]=dict(saturation=x['action_abs_gt_099'],mean_abs_z=x['pretanh_abs_mean'],
      mean_tanh_derivative=x['tanh_derivative_mean'])
 stats=dict(algorithm=a.algorithm,cost=a.cost,weight=a.weight,
     training_seed=44,updates=result['updates'],vector_steps=a.steps,
     train_completed_episodes=result['training_episodes_completed'],FP32=True,
     original_learner_and_V157_scenario_frozen=True,vanilla_algorithm=True,
     modified_MDP=(a.cost!='none'),Val100_not_yet_completed=True,
     actor_probes=vals,elapsed=round(time.monotonic()-start,2))
 (a.out/'V223_CAUSAL_RESULT.json').write_text(json.dumps(stats,indent=2)+'\n')
 print('V223_PASS',a.algorithm,a.cost,a.weight,a.steps,'sat',[(k,round(v['saturation'],4)) for k,v in vals.items()],flush=True)
if __name__=='__main__':main()
