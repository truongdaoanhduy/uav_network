#!/usr/bin/env python3
"""V137 conservative baseline replay/eval/disk configuration preflight.

A research budget calculator, NOT a claim about convergence or safe resource use.
No algorithm/environment dependency.
"""
from __future__ import annotations
import argparse,json,math,shutil
from pathlib import Path

def profile(envs,batch,capacity,updates,horizon,eval_interval,train_steps):
 if min(envs,batch,capacity,updates,horizon,train_steps)<1:
  raise ValueError("positive budget required")
 if capacity<batch or capacity<envs:
  raise ValueError("replay capacity smaller than training batch or one env batch")
 return dict(
  envs=envs,batch=batch,updates_per_vector_step=updates,
  replay_capacity_transitions=capacity,
  env_ratio_to_batch=envs/batch,
  mini_batch_per_env=batch/envs,
  replay_vector_window=capacity//envs,
  replay_horizon_fraction=capacity/(envs*horizon),
  optimizer_updates_per_collected_transition=updates/envs,
  replay_sample_draws_per_collected_transition=(updates*batch)/envs,
  total_environment_transitions=envs*train_steps,
  effective_rollout_horizons_per_environment=train_steps/horizon,
  total_optimizer_steps_upper=updates*train_steps,
  validation_checkpoints=(
   math.ceil(train_steps/eval_interval) if eval_interval else 0),
  x_axis_unit="environment transitions (all envs collected)",
  optimizer_update_unit="parameter update calls; separate from sample draws",
 )

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 for name,default in (("envs",64),("batch-size",128),("replay-capacity",131072),
                      ("updates-per-step",4),("horizon",900),("steps",9000),
                      ("eval-interval",900)):
  p.add_argument("--"+name,type=int,default=default)
 p.add_argument("--disk-path",type=Path,default=Path("/workspace"))
 p.add_argument("--observed-model-bytes",type=int,default=196_600_000)
 p.add_argument("--observed-resume-bytes",type=int,default=672_000_000)
 p.add_argument("--save-validation-snapshots",action="store_true")
 p.add_argument("--report",type=Path)
 args=p.parse_args(argv)
 result=profile(args.envs,args.batch_size,args.replay_capacity,args.updates_per_step,
                 args.horizon,args.eval_interval,args.steps)
 result["reference_provenance"]={
  "FlashSAC_GPU_default":"Holiday-Robot/FlashSAC README GPU: E1024 B2048",
  "FastTD3_HumanoidBench_default":"younggyoseo/FastTD3 fast_td3/hyperparams.py BaseArgs: E128 B32768, U2",
  "BenchMARL":"facebookresearch/BenchMARL base experiment config: per-task envs, train minibatch and eval interval, no universal E=B/2"}
 result["evidence_model_bytes_estimate"]=args.observed_model_bytes
 result["evidence_resume_bytes_estimate"]=args.observed_resume_bytes
 result["disk_snapshot_estimate_bytes"]=(result["validation_checkpoints"]*args.observed_model_bytes
                                         if args.save_validation_snapshots else 0)
 # Model-only snapshots, best and final, plus two atomic full-state copies.
 result["disk_suggested_free_bytes"]=(result["disk_snapshot_estimate_bytes"]+
                    3*args.observed_model_bytes+2*args.observed_resume_bytes)
 result["disk_free_bytes"]=shutil.disk_usage(args.disk_path).free
 result["disk_preflight_pass"]=result["disk_free_bytes"]>=result["disk_suggested_free_bytes"]
 result["approximate_disk_only_not_gpu_vram"]="Disk empirical sizes do not predict Warp CUDA allocations or throughput"
 result["settings_are_not_optimality_claim"]=True
 result["env_batch_rule_is_not_universal"]=True
 if args.report:
  args.report.parent.mkdir(parents=True,exist_ok=True)
  args.report.write_text(json.dumps(result,indent=2)+"\n")
 print(json.dumps(result,indent=2))
 return 0 if result["disk_preflight_pass"] else 2

if __name__=="__main__":
 raise SystemExit(main())
