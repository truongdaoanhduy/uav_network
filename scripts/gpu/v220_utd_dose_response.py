#!/usr/bin/env python3
"""Controlled MATD3 vector U=1/2 vs original U=4; untouched vanilla Actor/Critic and V157."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
from scripts.gpu.v206_actor_saturation_probe import evaluate
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--u',type=int,choices=(1,2),required=True)
 ap.add_argument('--out',type=Path,required=True)
 args=ap.parse_args()
 assert not args.out.exists()
 assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
 args.out.mkdir(parents=True)
 cmd,meta=plan_command(algorithm='matd3',mode='raw',output_dir=args.out,steps=240,actor_lr=.0003,policy_delay=2)
 cmd[1]=str(ROOT/'scripts/gpu/v220_intervention_runner.py')
 cmd[cmd.index('--updates-per-step')+1]=str(args.u)
 env=os.environ.copy()
 env.update(V214_LOG_DIR=str(args.out),V220_INTERVENTION='control',
     UAV_V218_ACCEL_MODE='0',UAV_V215_DISK_MODE='0',UAV_V215_DISK_PENALTY_WEIGHT='0',
     WANDB_MODE='disabled',PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'))
 assert cmd[cmd.index('--lr-schedule')+1]=='constant'
 assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_fp32'
 assert cmd[cmd.index('--scenario')+1].endswith('scenario_v157_ds_only_1km_step1000.yaml')
 (args.out/'EXACT_COMMAND.json').write_text(json.dumps(dict(cmd=cmd,estimated_updates=(240-128+1)*args.u,
     experimental_dose_only=args.u,default_unchanged=4,seed=44),indent=2)+'\n')
 start=time.monotonic()
 with (args.out/'console.log').open('w') as f:
  rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 stat=json.loads((args.out/'bounded_result.json').read_text())
 assert rc==1 and stat['world_steps']==240,stat
 assert stat['updates']==113*args.u,stat
 assert stat['v183_replay_backend']=='cuda_compact_fp32'
 ck=args.out/'actors/actor_step00000200.pt'
 d=evaluate(checkpoint=ck,algorithm='matd3')
 g=[json.loads(s) for s in (args.out/'critic_action_gradient.jsonl').read_text().splitlines()]
 res=dict(algorithm='matd3',seed=44,U=args.u,steps=240,updates=stat['updates'],
  actor_updates=stat['updates']//2,lr=3e-4,policy_delay=2,batch_size=2048,envs=1024,
  original_MATD3_model_unchanged=True,original_V157_unchanged=True,
  replay='cuda_compact_fp32',fullFP32=True,synthetic_counterfactual=False,
  probe_T200=d,critic_latest=g[-1],elapsed_s=round(time.monotonic()-start,2))
 (args.out/'V220_UTD_VERIFIED.json').write_text(json.dumps(res,indent=2)+'\n')
 print('V220_UTD_PASS',args.u,'UPDATES',stat['updates'],'T200SAT',d['action_abs_gt_099'],'Z',d['pretanh_abs_mean'])
if __name__=='__main__':main()
