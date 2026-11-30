"""V174 W&B/HF resource-aware canonical-only V157 launch; no model edits.

Run dry-run by default.  --execute starts paid training on currently connected
GPU. Per-checkpoint 100-slot evaluation lives in v174_checkpoint_pool_eval.py.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from scripts.gpu import v173_canonical_baseline_launch as canonical
from scripts.gpu.v174_resource_sampler import ResourceSampler

ROOT=Path(__file__).resolve().parents[2]
TRACKER=ROOT/"scripts/gpu/v174_tracking.py"


def parse_args(argv=None):
    if argv is None:
        argv=sys.argv[1:]
    features=argparse.ArgumentParser(add_help=False)
    features.add_argument("--resource-poll-sec",type=float,default=2.0)
    features.add_argument("--keep-validation-snapshots",type=int,default=0,
                          help="0 auto: up to 41 snapshots or total planned validation events")
    f,rest=features.parse_known_args(argv)
    # V174 observability cadence defaults to one snapshot/100 completed
    # TRAINING episodes; old V173 default (1000) remains unmodified.
    if not any(v=="--validation-every-episodes" or
               v.startswith("--validation-every-episodes=") for v in rest):
        rest=["--validation-every-episodes","100",*rest]
    args=canonical.parse_args(rest)
    if not 0.2<=f.resource_poll_sec<=60 or not math.isfinite(f.resource_poll_sec):
        features.error("Invalid resource sampling interval")
    if f.keep_validation_snapshots < 0 or f.keep_validation_snapshots>4096:
        features.error("Snapshot retention must be 0..4096")
    if args.validation_episodes>4096 or args.eval_episodes>4096:
        features.error("V174 maximum evaluation/test episodes is 4096")
    args.resource_poll_sec=f.resource_poll_sec
    max_events=(args.episodes+args.validation_every_episodes-1)//args.validation_every_episodes
    args.keep_snapshots=(f.keep_validation_snapshots or
        max(3,min(41,max_events)))
    return args


def memory_preflight(args):
    # Do not create output paths before all fail-closed preflights pass.
    check=argparse.Namespace(**vars(args))
    check.execute=False
    canonical.prior.preflight(check)
    if not all(canonical.frozen_pin_checks().values()):
        raise RuntimeError("Frozen baseline source/config SHA drift")
    if args.execute:
        path=args.runs_dir
        while not path.exists():
            path=path.parent
        free=shutil.disk_usage(path).free
        if free<5*1024**3:
            raise RuntimeError("Insufficient disk for immutable model snapshots")
        if args.checkpoint_interval:
            canonical.require_checkpoint_disk_budget(free,
                canonical.full_state_min_free_bytes(replay_capacity=500000,obs_dim=553))
        # Local snapshot retention on a shared 32GiB Vast disk is a budget.
        estimated=args.keep_snapshots*210*1024**2+2*210*1024**2
        if estimated+4*1024**3 > free:
            raise RuntimeError("Not enough free disk for requested validation snapshots")


def plan(args,alg,folder,runid):
    info=canonical.dry_plan(args,alg,folder,runid)
    info["tracking_command"][1]=str(TRACKER)
    info["resource_sampling_sec"]=args.resource_poll_sec
    info["resource_metrics"]="nvidia-smi all GPUs; /proc training PID RSS/HWM CPU; host CPU/RAM"
    info["resource_output"]=str(folder/"result.resources.jsonl")
    info["snapshot_retention"]=args.keep_snapshots
    info["hf_snapshot_upload"]="incremental if HF_TOKEN dataset authenticated"
    info["checkpoint_pool"]="optional v174_checkpoint_pool_eval.py --capacity 4096 --group-size 100"
    info["eval_policy"]=(
        "Validation distinct from final heldout; pool groups are unpaired diagnostics only")
    return info


def run_one(args,alg):
    runid="v174"+uuid.uuid4().hex[:12]
    folder=args.runs_dir/f"v174_{alg}_seed{args.seed}_{runid}"
    info=plan(args,alg,folder,runid)
    if not args.execute:
        print(json.dumps(info,indent=2,allow_nan=False))
        return 0
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"execution_plan.json").write_text(json.dumps(info,indent=2)+"\n")
    env=os.environ.copy()
    env["PYTHONPATH"]=os.pathsep.join([str(ROOT),
            str(ROOT/"research/zhang_xue/src"),env.get("PYTHONPATH","")])
    result=folder/"result.json"
    with (folder/"training.stdout.log").open("a") as train_log,(
        folder/"tracking.stdout.log").open("a") as track_log:
        tracker=subprocess.Popen(info["tracking_command"],cwd=ROOT,
                env=env,stdout=track_log,stderr=subprocess.STDOUT)
        trainer=None
        monitor=None
        status=1
        try:
            trainer=subprocess.Popen(info["training_command"],cwd=ROOT,
                    env=env,stdout=train_log,stderr=subprocess.STDOUT)
            monitor=ResourceSampler(pid=trainer.pid,result=result,
                      envs=args.envs,sample_period_sec=args.resource_poll_sec)
            while trainer.poll() is None:
                try:
                    monitor.sample()
                except (OSError,ValueError,RuntimeError) as error:
                    (folder/"resource_sampler_errors.log").open("a").write(
                        type(error).__name__+"\n")
                time.sleep(args.resource_poll_sec)
            status=int(trainer.wait())
            try:
                monitor.sample()
            except (OSError,ValueError,RuntimeError):
                pass
        finally:
            peak=monitor.close() if monitor is not None else None
            if trainer is not None and trainer.poll() is None:
                trainer.terminate()
            try:
                tracker.wait(timeout=120 if status==0 else 30)
            except subprocess.TimeoutExpired:
                tracker.terminate()
                tracker.wait(timeout=10)
            report=dict(run_id=runid,algorithm=alg,training_exit_code=status,
                tracking_exit_code=tracker.returncode,resource_peaks=peak,
                resource_samples=peak["samples"] if peak else 0)
            (folder/"supervisor_result.json").write_text(json.dumps(
                report,indent=2,allow_nan=False)+"\n")
            print(json.dumps(report,indent=2,allow_nan=False))
        return status if status else (0 if tracker.returncode==0 else 5)


def main(argv=None):
    args=parse_args(argv)
    memory_preflight(args)
    if args.execute:
        args.runs_dir.mkdir(parents=True,exist_ok=True)
    for alg in (("masac","matd3") if args.algorithm=="both" else (args.algorithm,)):
        code=run_one(args,alg)
        if code:
            return code
    return 0


if __name__=="__main__":
    raise SystemExit(main())
