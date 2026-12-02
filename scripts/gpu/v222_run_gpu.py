#!/usr/bin/env python3
"""V222 isolated scenario component test: one reward component or 500 map features at a time."""
from pathlib import Path
import os,sys,subprocess,argparse,json,hashlib,time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
from scripts.gpu.v206_actor_saturation_probe import evaluate
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--mode',choices=('control','drop_firstvisit','drop_delivery','drop_shield_penalty','obs_map_zero'),required=True)
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--steps',type=int,choices=(240,1000),default=240)
 a=p.parse_args()
 assert not a.out.exists()
 assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
 a.out.mkdir(parents=True)
 cmd,meta=plan_command(algorithm='matd3',mode='raw',output_dir=a.out,steps=a.steps,actor_lr=.0003,policy_delay=2)
 cmd[1]=str(ROOT/'scripts/gpu/v222_runner.py')
 env=os.environ.copy()
 env.update(V214_LOG_DIR=str(a.out),V222_MODE=a.mode,
    UAV_V218_ACCEL_MODE='0',UAV_V215_DISK_MODE='0',
    UAV_V215_DISK_PENALTY_WEIGHT='0',WANDB_MODE='disabled',
    PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'))
 assert cmd[cmd.index('--scenario')+1].endswith('scenario_v157_ds_only_1km_step1000.yaml')
 assert cmd[cmd.index('--lr-schedule')+1]=='constant'
 assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_fp32'
 assert cmd[cmd.index('--updates-per-step')+1]=='4'
 assert cmd[cmd.index('--batch-size')+1]=='2048'
 (a.out/'V222_EXACT_COMMAND.json').write_text(json.dumps(dict(cmd=cmd,mode=a.mode),indent=2)+'\n')
 t=time.monotonic()
 with (a.out/'console.log').open('w') as f:
  rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 status=json.loads((a.out/'bounded_result.json').read_text())
 assert rc==1 and status['world_steps']==a.steps and status['updates']==4*(a.steps-127)
 if a.mode=='obs_map_zero':
  # Matched exact actor observation transform from training, NOT raw V206 default.
  sat={}
  for t in ((0,100,200) if a.steps==240 else (0,200,1000)):
   f=a.out/f'actor_probe_step{t:08d}_masked_obs.json'
   cmd_p=[sys.executable,str(ROOT/'scripts/gpu/v222_masked_map_geometry.py'),
      '--checkpoint',str(a.out/f'actors/actor_step{t:08d}.pt'), '--output',str(f)]
   cp=subprocess.run(cmd_p,cwd=ROOT,env=env,capture_output=True,text=True)
   if cp.returncode:raise RuntimeError('Masked actor probe failed: '+cp.stdout+cp.stderr)
   dat=json.loads(f.read_text())
   sat[str(t)]=dict(pretanh_abs_mean=dat['z_abs_mean'],
       action_abs_gt_099=dat['saturation_per_coord099'],
       disk_outside_fraction=dat['disk_outside_fraction'])
 else:
  sat={str(i):evaluate(checkpoint=a.out/f'actors/actor_step{i:08d}.pt',algorithm='matd3')
       for i in ((0,100,200) if a.steps==240 else (0,200,1000))}
 data=dict(mode=a.mode,seed=44,worlds=1024,batch=2048,U=4,FP32=True,
  lr=.0003,policy_delay=2,full_horizon_done=False,vector_steps=a.steps,updates=status['updates'],
  original_model_and_V157_source_unchanged=True,learning_reward_intervened=a.mode in
  ('drop_firstvisit','drop_delivery','drop_shield_penalty'),
  observation_intervened=a.mode=='obs_map_zero',
  probe={k:dict(z=x['pretanh_abs_mean'],sat=x['action_abs_gt_099']) for k,x in sat.items()},
  elapsed=round(time.monotonic()-t,2))
 (a.out/'V222_VERIFIED.json').write_text(json.dumps(data,indent=2)+'\n')
 print('V222_PASS',a.mode,data['probe'],flush=True)
if __name__=='__main__':main()
