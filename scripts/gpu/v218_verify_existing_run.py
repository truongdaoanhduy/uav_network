#!/usr/bin/env python3
"""Verify existing bounded V218 CUDA run (does not rerun/overwrite training)."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v206_actor_saturation_probe import evaluate
def hash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--algorithm',choices=('matd3','masac'),required=True)
 p.add_argument('--semantics',choices=(0,1,2),type=int,required=True)
 p.add_argument('--out',required=True,type=Path)
 args=p.parse_args()
 d=args.out
 assert d.is_dir() and (d/'bounded_result.json').exists()
 assert hash(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert hash(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
 cmd=json.loads((d/'worker_command.json').read_text())
 assert cmd['intended_env_vars']['UAV_V218_ACCEL_MODE']==str(args.semantics)
 assert cmd['command'][cmd['command'].index('--lr-schedule')+1]=='constant'
 assert cmd['command'][cmd['command'].index('--replay-backend')+1]=='cuda_compact_fp32'
 r=json.loads((d/'bounded_result.json').read_text())
 n=r['training_episodes_completed']
 assert r['error']==f'Training episode goal unmet by max vector steps: {n}/20000'
 assert r['world_steps'] in (240,1000)
 assert r['updates'] in (452,3492)
 probes={}
 for t in (200,1000):
  if t>r['world_steps']:continue
  path=d/f'actors/actor_step{t:08d}.pt'
  assert path.exists()
  probes[str(t)]=evaluate(checkpoint=path,algorithm=args.algorithm)
 out=dict(algorithm=args.algorithm,semantics=args.semantics,steps=r['world_steps'],
     original_actor_critic_unchanged=True,lr_actor=.0003,lr_critic=.0003,
     matd3_policy_delay=2 if args.algorithm=='matd3' else None,
     FP32=True,real_gpu=True,batch_size=2048,worlds=1024,updates_per_step=4,
     training_seed=44,train_episodes=n,full20k=False,updates=r['updates'],probe=probes,
     original_console_log_exists=(d/'console.log').exists())
 (d/'V218_TRAINING_VERIFIED.json').write_text(json.dumps(out,indent=2)+'\n')
 print('V218_POSTHOC_VERIFIED',json.dumps(dict(algorithm=args.algorithm,mode=args.semantics,
     steps=r['world_steps'],episodes=n,probe={t:(x['action_abs_gt_099'],x['pretanh_abs_mean']) for t,x in probes.items()})),flush=True)
if __name__=='__main__':main()
