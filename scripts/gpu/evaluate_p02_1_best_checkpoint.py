#!/usr/bin/env python3
"""Evaluate a best-validation canonical P02 model on untouched held-out worlds.

No training, no score-based model selection. --checkpoint must have been chosen
using validation_seed=20044, NOT by heldout eval_seed=10044.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from run_v115_canonical_ds_baseline import (
    DEFAULT_SCENARIO, DEFAULT_LEARNER_CFG,
    V118_CANONICAL_SCENARIO_SHA256,V118_CANONICAL_LEARNER_SHA256,_validate_pinned,
)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--algorithm",choices=["matd3","masac"],required=True)
 p.add_argument("--checkpoint",type=Path,required=True)
 p.add_argument("--train-seed",type=int,required=True)
 p.add_argument("--eval-seed",type=int,default=10044)
 p.add_argument("--eval-episodes",type=int,default=20)
 p.add_argument("--scenario",type=Path,default=DEFAULT_SCENARIO)
 p.add_argument("--learner-config",type=Path,default=DEFAULT_LEARNER_CFG)
 p.add_argument("--world-device",default="cuda:0")
 p.add_argument("--learner-device",default="cuda:0")
 p.add_argument("--output",type=Path,required=True)
 a=p.parse_args()
 if a.eval_seed==a.train_seed or a.eval_seed==20044:
  p.error("Heldout evaluation must be distinct from training and validation seeds")
 if a.eval_episodes<1 or a.output.exists():p.error("Need positive eval episodes and fresh output")
 if not a.checkpoint.is_file():p.error("Best-validation checkpoint not found")
 if not a.checkpoint.name.endswith(".best.pt"):
  p.error("Checkpoint must be best model selected on separate validation")
 _validate_pinned(a.scenario,V118_CANONICAL_SCENARIO_SHA256,"scenario")
 _validate_pinned(a.learner_config,V118_CANONICAL_LEARNER_SHA256,"learner")
 import torch
 from uav_network.algorithms.baselines.canonical_continuous import (
     CanonicalContinuousMATD3,CanonicalContinuousMASAC)
 from episode_metrics_v87 import evaluate_policy_heldout
 cls=CanonicalContinuousMATD3 if a.algorithm=="matd3" else CanonicalContinuousMASAC
 checkpoint_digest=__import__("hashlib").sha256(a.checkpoint.read_bytes()).hexdigest()
 with torch.no_grad():
  learner=cls.load(a.checkpoint,device=a.learner_device)
  evaluation=evaluate_policy_heldout(
   learner,a.scenario,[],episodes=a.eval_episodes,eval_seed=a.eval_seed,
   horizon=900,world_device=a.world_device,learner_device=a.learner_device,
  )
 row={"algorithm":a.algorithm,"train_seed":a.train_seed,"selection":"best",
      "checkpoint":str(a.checkpoint),"checkpoint_sha256":checkpoint_digest,
      "scenario_sha256":V118_CANONICAL_SCENARIO_SHA256,
      "evaluation":evaluation}
 a.output.parent.mkdir(parents=True,exist_ok=True)
 a.output.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
 print(json.dumps({"selection":"best","algorithm":a.algorithm,
                  "train_seed":a.train_seed,"metrics":evaluation["metrics"]},indent=2))
 return 0

if __name__=="__main__":raise SystemExit(main())
