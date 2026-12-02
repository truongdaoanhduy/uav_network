#!/usr/bin/env python3
"""Bounded opt-in real-GPU critic-gradient experiment; original baseline only."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
from scripts.gpu.v206_actor_saturation_probe import evaluate
def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--algorithm',choices=('matd3','masac'),required=True)
 p.add_argument('--mode',choices=('raw','semantic_centered'),default='raw')
 p.add_argument('--out',type=Path,required=True)
 a=p.parse_args()
 if a.mode=='semantic_centered' and a.algorithm!='matd3':raise ValueError('No extra MASAC centered sweep')
 assert hashfile(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert hashfile(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
 if a.out.exists():raise FileExistsError(a.out)
 a.out.mkdir(parents=True)
 cmd,meta=plan_command(algorithm=a.algorithm,mode="raw",output_dir=a.out,steps=240,
                       actor_lr=.0003,policy_delay=2)
 cmd[cmd.index('--v211-observation-transform')+1]=a.mode
 cmd[1]=str(ROOT/'scripts/gpu/v217_observe_runner.py')
 assert cmd[cmd.index('--lr-schedule')+1]=='constant'
 assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_fp32'
 assert cmd[cmd.index('--fp32-matmul-precision')+1]=='highest'
 env=dict(os.environ)
 env.update(PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'),
   WANDB_MODE='disabled',V217_LOG_DIR=str(a.out),V214_LOG_DIR=str(a.out),
   UAV_V215_DISK_MODE='0',UAV_V215_DISK_PENALTY_WEIGHT='0')
 (a.out/'worker_command.json').write_text(json.dumps(dict(cmd=cmd,meta=meta),indent=2))
 start=time.monotonic()
 with (a.out/'console.log').open('w') as f:
    r=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
 d=json.loads((a.out/'bounded_result.json').read_text())
 assert r.returncode==1 and d['world_steps']==240 and d['updates']==452 and d['v183_replay_backend']=='cuda_compact_fp32'
 assert d['error']=='Training episode goal unmet by max vector steps: 0/20000'
 rows=[json.loads(x) for x in (a.out/'V217_TRAINED_CRITIC_NULL_GRADIENT.jsonl').read_text().splitlines()]
 assert [x['updates'] for x in rows]==[1,2,8,32,64,128,192,256,448]
 pr=evaluate(checkpoint=a.out/'actors/actor_step00000200.pt',algorithm=a.algorithm)
 assert pr['v211_observation_transform']==a.mode
 out=dict(algorithm=a.algorithm,mode=a.mode,seed=44,steps=240,updates=452,FP32=True,
  E=1024,B=2048,U=4,LR=.0003,policy_delay=2 if a.algorithm=='matd3' else None,
  final=rows[-1],first=rows[0],actor_checkpoint_T200=pr,
  bounded_training_full20k=False,val100_new_not_run=True,elapsed_s=round(time.monotonic()-start,2))
 (a.out/'V217_REAL_GPU_VERIFIED.json').write_text(json.dumps(out,indent=2))
 print('V217_GPU_GRADIENT_PASS',json.dumps({k:v for k,v in out.items() if k not in ('final','first','actor_checkpoint_T200')}),flush=True)
 print('GRADIENT_FINAL',json.dumps({k:rows[-1][k] for k in ('q1_equiv_abs_mean','q2_equiv_abs_mean',
     'q1_radial_gradient_abs_mean','autograd_vs_central_fd_mae','onpolicy_null_fraction_mean','onpolicy_q1_noninvariance_abs_mean')}),flush=True)
if __name__=='__main__':main()
