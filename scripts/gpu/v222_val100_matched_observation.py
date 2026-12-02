#!/usr/bin/env python3
"""Proper Val100 of a V222 map-zero actor. Intercepts observations before Actor, leaves comm mask intact.
Strict original V157 scenario/physical shield; only learner observation preprocessing changed.
"""
from __future__ import annotations
import hashlib,json,sys,time,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v176_deferred_eval import CanonicalActorAdapter,validate_eval_result
from scripts.gpu.episode_metrics_v87 import evaluate_policy_heldout
from scripts.gpu import v173_canonical_baseline_launch as frozen
import torch,warp as wp
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--checkpoint',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--mode',choices=('raw','map_zero'),required=True)
 a=p.parse_args()
 assert a.checkpoint.is_file()
 assert not a.output.exists()
 wp.init();t=time.monotonic()
 adapter=CanonicalActorAdapter(a.checkpoint,'matd3','cuda:0')
 old=adapter.act_batch
 if a.mode=='map_zero':
  def act_batch_mask(obs,deterministic=False,return_tensors=False,step=0):
   v=torch.as_tensor(obs,device='cuda:0',dtype=torch.float32).clone()
   assert v.shape[-1]==553
   v[...,14:514]=0.0
   return old(v,deterministic=deterministic,return_tensors=return_tensors,step=step)
  adapter.act_batch=act_batch_mask
 res=evaluate_policy_heldout(adapter,frozen.prior.V157,(),episodes=100,eval_seed=144044,
       horizon=1000,world_device='cuda:0',learner_device='cuda:0',
       strict_braking_terminate=False,include_local_ds_metrics=True)
 validate_eval_result(res,episodes=100,seed=144044,require_local_ds=True)
 out=dict(checkpoint=str(a.checkpoint),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
    input_transform_mode=a.mode,worlds=100,seed=144044,completed=True,
    full_physical_safety_shield=True,V157_frozen=True,elapsed=round(time.monotonic()-t,2),
    metrics_mean={k:v['mean'] for k,v in res['metrics'].items()},raw=res)
 a.output.parent.mkdir(parents=True,exist_ok=True)
 a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print('V222_VAL100_MATCHED_PASS',a.mode,{k:round(out['metrics_mean'][k],3) for k in ('return','gcs_delivery_pct','team_coverage_pct')})
if __name__=='__main__':main()
