#!/usr/bin/env python3
"""Inspect existing V220 real GPU causal run; no reruns. SHA/source checks and snapshots."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v206_actor_saturation_probe import evaluate
def sh(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--dir',type=Path,required=True)
 ap.add_argument('--algorithm',choices=('matd3','masac'),required=True)
 ap.add_argument('--mode',required=True)
 args=ap.parse_args()
 assert sh(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert sh(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
 p=args.dir
 assert (p/'EXACT_COMMAND_AND_INTERVENTION.json').exists()
 command=json.loads((p/'EXACT_COMMAND_AND_INTERVENTION.json').read_text())
 assert command['env_diff']['V220_INTERVENTION']==args.mode
 d=json.loads((p/'bounded_result.json').read_text())
 assert d['world_steps']==240 and d['updates']==452,d
 assert d['error'].startswith('Training episode goal unmet by max vector steps:')
 stats={str(t):evaluate(checkpoint=p/f'actors/actor_step{t:08d}.pt',algorithm=args.algorithm) for t in (0,100,200)}
 grad=[json.loads(x) for x in (p/'critic_action_gradient.jsonl').read_text().splitlines()]
 shield=[json.loads(x) for x in (p/'world_shield_layers.jsonl').read_text().splitlines()]
 extra=[]
 for name in ('v220_intervention_trace.jsonl','v220_masac_entropy_trace.jsonl'):
  f=p/name
  if f.exists():
   try:extra.extend(json.loads(x) for x in f.read_text().splitlines())
   except json.JSONDecodeError:pass
 result=dict(algorithm=args.algorithm,intervention=args.mode,steps=240,updates=452,
     original_source_unchanged=True,original_scenario_unchanged=True,
     train_seed=44,envs=1024,batch=2048,U=4,lr=.0003,
     FP32=True,full20k=False,actor={k:dict(z_abs=v['pretanh_abs_mean'],
        saturation=v['action_abs_gt_099'],jacobian=v['tanh_derivative_mean']) for k,v in stats.items()},
     gradients={str(x['updates']):dict(Q1_action_gradient=x['dq1_da_abs_mean'],
         Q1_outward=x['q1_outward_frac'],sat=x['saturation_099']) for x in grad},
     intervention_trace=extra)
 (p/'V220_CAUSAL_RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
 print('POSTHOC_VERIFIED',args.algorithm,args.mode,'T200',result['actor']['200'])
if __name__=='__main__':main()
