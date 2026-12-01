"""V180 canonical V157 E4096/B8192 train20k -> Actor100 -> paired Val100 -> best Test1000.
Dry-run by default; --execute is an explicit billable main-training action.
Training log is V175 unchanged. All snapshots are immutable Actor-only weights.
Final Test never scores the final unselected policy.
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
# Allow documented `python scripts/gpu/v176_deferred_launch.py` from repo root
# without relying on an externally exported PYTHONPATH.
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from scripts.gpu import v173_canonical_baseline_launch as canonical
from scripts.gpu.v174_resource_sampler import ResourceSampler
TRACKER=ROOT/"scripts/gpu/v176_tracking.py"
EVALUATOR=ROOT/"scripts/gpu/v176_deferred_eval.py"
def parse_args(argv=None):
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--replay-backend",choices=("cpu_ram","disk_mmap","cuda_compact_fp16","cuda_compact_fp32"),default="cpu_ram")
    p.add_argument("--gpu-mode",choices=("dual","single","auto"),default="dual",
                   help="V197 opt-in: dual=cuda0/cuda1 (V196 default), single=cuda0/cuda0, auto=detected")
    p.add_argument("--v197-vast-1gpu",action="store_true",
                   help="Opt-in Vast 12GiB capacity 524288 instead of V196 1024000; requires --gpu-mode single/auto")
    p.add_argument("--v196-fast-t4-profile",action="store_true",
                   help="Opt-in E1024/B2048, Train10-12k, replay1.024M FP16 cuda:1")
    p.add_argument("--v196-fused-adam",action="store_true",
                   help="Use fresh PyTorch fused Adam for the experimental CUDA learner")
    p.add_argument("--v196-batched-critics",action="store_true")
    p.add_argument("--v199-independent-bmm",action="store_true",help="Opt-in original independent actors with BMM, never parameter sharing")
    p.add_argument("--v200-flex-baseline",action="store_true",help="Opt-in E/B/U/R/episodes pilot sweep; no algo changes")
    p.add_argument("--v207-actor-batchnorm",action="store_true",
                   help="EXPERIMENTAL actor-only BatchNorm1d; not vanilla baseline; Val100/Test1000 remains")
    p.add_argument("--v200-updates-per-step",type=int,default=4)
    p.add_argument("--v200-replay-capacity",type=int,default=None)
    p.add_argument("--v200-snapshot-stride",type=int,choices=(100,250,500,1000,2000,4000,8000),default=100,
                   help="Actor bank cadence; paired Val100 per snapshot, default V199=100")
    p.add_argument("--fp32-matmul-precision",choices=("highest","high"),default="highest",help="highest=IEEE reference, high=opt-in TF32 numerical ablation")
    p.add_argument("--v196-amp-fp16",action="store_true")
    p.add_argument("--v197-amp-bf16",action="store_true",help="Experimental BF16 CUDA critic GEMM (RTX3060+, no GradScaler)")
    p.add_argument("--replay-mmap-root",type=Path,default=None)
    p.add_argument("--kaggle-account",default=None)
    p.add_argument("--kaggle-url",default=None)
    p.add_argument("--resource-poll-sec",type=float,default=2.0)
    p.add_argument("--parameter-sharing",action="store_true",help="V192 experimental shared actor (MATD3/MASAC), no change to frozen scenario")
    p.add_argument("--dual-gpu-pooled-eval",action="store_true",
                   help="V193 after Val100/Test1000: 2x4096 Warp env, 100 per checkpoint, UNPAIRED diagnostic only")
    p.add_argument("--episode-observability",action=argparse.BooleanOptionalAction,default=True,
                   help="V190: future TRAINING runs archive lossless episodes and 32/64/128 W&B windows")
    p.add_argument("--episode-window-sizes",default="32,64,128")
    p.add_argument("--resume-post-training",type=Path,default=None,
                   help="Recover completed Training then Val100/best/Test1000; does not resume Training")
    p.add_argument("--tracking-ready-timeout-sec",type=float,default=120.0)
    p.add_argument("--tracking-finish-timeout-sec",type=float,default=900.0)
    p.add_argument("--strict-hf",action=argparse.BooleanOptionalAction,default=True,
                   help="Fail closed on HF upload errors (default for the canonical full flow)")
    f,remain=p.parse_known_args(argv)
    if not 0.2<=f.resource_poll_sec<=60 or not math.isfinite(f.resource_poll_sec):
        p.error("Invalid resource poll interval")
    if (not math.isfinite(f.tracking_ready_timeout_sec) or
        not 1<=f.tracking_ready_timeout_sec<=600 or
        not math.isfinite(f.tracking_finish_timeout_sec) or
        not 30<=f.tracking_finish_timeout_sec<=7200):
        p.error("Invalid tracking startup/finalization timeout")
    if not any(x=="--episodes" or x.startswith("--episodes=") for x in remain):
        remain=["--episodes","11000" if f.v196_fast_t4_profile else "20000",*remain]
    if not any(x=="--eval-episodes" or x.startswith("--eval-episodes=") for x in remain):
        remain=["--eval-episodes","1000",*remain]
    if not any(x=="--validation-episodes" or x.startswith("--validation-episodes=") for x in remain):
        remain=["--validation-episodes","100",*remain]
    # Historical V173 keeps its old defaults; V180 deferred full flow uses E4096/B8192.
    for flag, value in (("--envs", "1024" if f.v196_fast_t4_profile else "4096"),
                        ("--batch-size", "2048" if f.v196_fast_t4_profile else "8192")):
        if not any(x == flag or x.startswith(flag + "=") for x in remain):
            remain = [flag, value, *remain]
    from scripts.gpu.v200_flexible_config import ensure_launcher_gpu_devices
    remain,selected=ensure_launcher_gpu_devices(f,remain,canonical,p)
    args=canonical.parse_args(remain)
    fast=bool(f.v196_fast_t4_profile)
    if f.v200_flex_baseline and not fast:p.error('V200 flex requires fast CUDA baseline profile')
    if f.v207_actor_batchnorm and not (
            f.v200_flex_baseline and f.v196_batched_critics
            and f.replay_backend=='cuda_compact_fp32'
            and f.fp32_matmul_precision=='highest'
            and (f.parameter_sharing or f.v199_independent_bmm)):
        p.error('V207 BN requires explicit FP32 fast BMM flex experiment (not canonical vanilla)')
    if not f.v200_flex_baseline and (f.v200_replay_capacity or f.v200_updates_per_step!=4 or f.v200_snapshot_stride!=100):
        p.error('V200 pilot tuning flags require --v200-flex-baseline')
    if f.v199_independent_bmm and (not fast or not f.v196_batched_critics or f.parameter_sharing or f.v196_amp_fp16):
        p.error("V199 independent BMM requires fast profile + batched critics, no shared actor or FP16")
    if f.v197_vast_1gpu and (not fast or f.gpu_mode=="dual" or args.learner_device!="cuda:0"):
        p.error("V197 Vast 1GPU requires --v196-fast-t4-profile and --gpu-mode single/auto resolving to cuda:0")
    if f.gpu_mode != "dual" and not fast:
        p.error("--gpu-mode single/auto requires --v196-fast-t4-profile")
    if fast and f.v200_flex_baseline:
        from scripts.gpu.v200_flexible_config import validate_launcher
        validate_launcher(args=args,f=f,parser=p)
    elif fast:
        if (not 10000<=args.episodes<=12000 or args.envs!=1024 or args.batch_size!=2048
            or args.eval_episodes!=1000 or args.validation_episodes!=100
            or args.log_interval!=100 or args.seed>2**31-1-200000 or args.resume_state
            or f.replay_backend not in ('cuda_compact_fp16','cuda_compact_fp32') or
            args.world_device!="cuda:0" or args.learner_device!=("cuda:0" if f.gpu_mode=="single" or (f.gpu_mode=="auto" and selected["gpu_mode"]=="single") else "cuda:1") or
            f.dual_gpu_pooled_eval or args.checkpoint_interval or
            (f.v196_batched_critics and not (f.parameter_sharing or f.v199_independent_bmm)) or
            (f.v196_amp_fp16 and not f.v196_batched_critics) or
            (f.v197_amp_bf16 and not f.v196_batched_critics) or
            (f.v197_amp_bf16 and f.v196_amp_fp16)):
            p.error("V196 fast profile requires Train10-12k/E1024/B2048/U4/Val100/Test1000, cuda0 world/cuda1 learner, compact GPU replay, no pooled eval")
        args.replay_capacity=524_288 if f.v197_vast_1gpu else 1_024_000
    elif (args.episodes!=20000 or args.eval_episodes!=1000
        or args.validation_episodes!=100 or args.log_interval!=100
        or args.seed>2**31-1-200000 or args.resume_state
        or args.envs!=4096 or args.batch_size!=8192):
        p.error("V180 requires E4096/B8192/Train20k/log100/Val100/Test1000 and fresh run")
    elif f.replay_backend in ('cuda_compact_fp16','cuda_compact_fp32') or f.v196_fused_adam or f.v196_batched_critics or f.v196_amp_fp16 or f.v197_amp_bf16:
        p.error("V196 CUDA replay and fused Adam require --v196-fast-t4-profile")
    from scripts.gpu.v190_episode_observability import windows_from_string
    try:args.episode_window_sizes=",".join(map(str,windows_from_string(f.episode_window_sizes)))
    except ValueError as exc:p.error(str(exc))
    args.episode_observability=f.episode_observability
    args.parameter_sharing=bool(f.parameter_sharing)
    args.v196_fast_t4_profile=fast
    args.gpu_mode=(selected["gpu_mode"] if fast and f.gpu_mode=="auto" else f.gpu_mode)
    args.v197_vast_1gpu=bool(f.v197_vast_1gpu)
    args.v196_fused_adam=bool(f.v196_fused_adam)
    args.v196_batched_critics=bool(f.v196_batched_critics)
    args.v199_independent_bmm=bool(f.v199_independent_bmm)
    args.v200_flex_baseline=bool(f.v200_flex_baseline)
    args.v207_actor_batchnorm=bool(f.v207_actor_batchnorm)
    args.v200_snapshot_stride=int(f.v200_snapshot_stride)
    args.fp32_matmul_precision=f.fp32_matmul_precision
    args.v196_amp_fp16=bool(f.v196_amp_fp16)
    args.v197_amp_bf16=bool(f.v197_amp_bf16)
    args.dual_gpu_pooled_eval=bool(f.dual_gpu_pooled_eval)
    if args.parameter_sharing and (f.resume_post_training or args.checkpoint_interval or args.resume_state or getattr(args,"v147_inactive_agent_mask",False) or getattr(args,"v149_per_agent_alpha",False)):
        p.error("V192 shared actor requires fresh training with actor-only checkpoint bank, not full-state resume")
    args.resource_poll_sec=f.resource_poll_sec
    args.tracking_ready_timeout_sec=f.tracking_ready_timeout_sec
    args.tracking_finish_timeout_sec=f.tracking_finish_timeout_sec
    args.strict_hf=f.strict_hf
    args.replay_backend=f.replay_backend
    args.replay_mmap_root=f.replay_mmap_root
    from scripts.gpu.v184_wandb_metadata import kaggle_identity
    try:
        kaggle_identity(f.kaggle_account,f.kaggle_url)
    except ValueError as exc:
        p.error(str(exc))
    args.kaggle_account=f.kaggle_account
    args.kaggle_url=f.kaggle_url
    if args.replay_backend=="disk_mmap":
        if args.replay_mmap_root is None or not args.replay_mmap_root.is_dir():
            p.error("disk_mmap requires an existing --replay-mmap-root folder")
        if args.checkpoint_interval or args.resume_state:
            p.error("disk_mmap does not support full-state training resume/checkpoints")
    elif args.replay_mmap_root is not None:
        p.error("--replay-mmap-root only valid with --replay-backend disk_mmap")
    args.resume_post_training=f.resume_post_training
    if args.resume_post_training and (not args.execute or args.algorithm=="both"):
        p.error("--resume-post-training requires --execute and one algorithm")
    return args
def _replace_value(cmd:list[str],name:str,value:str)->None:
    i=cmd.index(name)
    cmd[i+1]=value
def plan(args,algorithm:str,folder:Path,runid:str)->dict:
    info=canonical.dry_plan(args,algorithm,folder,runid)
    cmd=info["training_command"]
    if getattr(args,"parameter_sharing",False):cmd.append("--share-actor-parameters")
    if getattr(args,"v207_actor_batchnorm",False):cmd.append("--v207-actor-batchnorm")
    if getattr(args,"episode_observability",False):
        # Explicit raw-first contract, independent of future CLI defaults.
        cmd.extend(["--episode-raw-logging","--episode-window-sizes",args.episode_window_sizes,
                    "--forensic-optimizer-log","--forensic-reward-log"])
    if args.replay_backend=="disk_mmap":
        location=args.replay_mmap_root/folder.name
        cmd.extend(["--replay-backend","disk_mmap","--replay-mmap-dir",str(location)])
    if getattr(args,"v196_fast_t4_profile",False):
        _replace_value(cmd,"--replay-capacity",str(args.replay_capacity))
        cmd.extend(["--replay-backend",args.replay_backend,"--fast-t4-profile"])
        if getattr(args,"v197_vast_1gpu",False):cmd.append("--v197-single-gpu-compact")
        if getattr(args,"v200_flex_baseline",False):cmd.append("--v200-flex-baseline")
        if getattr(args,"v196_fused_adam",False):cmd.append("--fused-adam")
        if getattr(args,"v196_batched_critics",False):cmd.append("--batched-critics")
        if getattr(args,"v199_independent_bmm",False):
            cmd.append("--independent-bmm")
            _replace_value(cmd,"--lr-schedule","constant")
        cmd.extend(["--fp32-matmul-precision",args.fp32_matmul_precision])
        if getattr(args,"v196_amp_fp16",False):cmd.append("--amp-fp16")
        if getattr(args,"v197_amp_bf16",False):cmd.append("--amp-bf16")
    if getattr(args,"v200_flex_baseline",False):
        _replace_value(cmd,"--lr-schedule","constant")
        _replace_value(cmd,"--updates-per-step",str(args.updates_per_step))
    _replace_value(cmd,"--validation-every-episodes","0")
    _replace_value(cmd,"--eval-episodes","0")
    cmd.remove("--save-validation-snapshots")
    cmd.extend(["--no-save-validation-snapshots",
        "--deferred-actor-every-vector-steps",str(getattr(args,"v200_snapshot_stride",100)),
        "--deferred-actor-dir",str(folder/"actors")])
    track=info["tracking_command"]
    track[1]=str(TRACKER)
    # The V173 monitor command used "--follow"; V176's own tracker
    # follows its immutable complete.marker by design and rejects that CLI.
    track[:]=[v for v in track if v!="--follow"]
    track.extend(["--complete-marker",str(folder/"complete.marker")])
    track.extend(["--replay-backend",args.replay_backend])
    if getattr(args,"kaggle_account",None):
        track.extend(["--kaggle-account",args.kaggle_account,
                      "--kaggle-url",args.kaggle_url])
    if args.strict_hf:
        track.append("--strict-hf")
    pool_cmd=([sys.executable,str(ROOT/"scripts/gpu/v193_dual_gpu_pool_eval.py"),
               "--actor-bank",str(folder/"actors"),"--algorithm",algorithm,
               "--eval-seed",str(args.seed+300000),
               "--output",str(folder/"result.dual_gpu_pool.json")]
              if getattr(args,"dual_gpu_pooled_eval",False) else None)
    val_cmd=[sys.executable,str(EVALUATOR),
             "--result",str(folder/"result.json"),"--algorithm",algorithm,
             "--validation-seed",str(args.seed+100000),
             "--test-seed",str(args.seed+200000),
             "--validation-episodes","100","--test-episodes","1000",
             "--world-device",args.world_device,"--learner-device",args.learner_device]
    info.update(
        gpu_mode=getattr(args,"gpu_mode","dual"),
        v197_vast_1gpu=bool(getattr(args,"v197_vast_1gpu",False)),
        v196_fast_t4_profile=bool(getattr(args,"v196_fast_t4_profile",False)),
        v196_storage_dtype=("fp32_observation_fp32_training" if args.replay_backend=='cuda_compact_fp32'
                            else "fp16_observation_fp32_training" if getattr(args,"v196_fast_t4_profile",False)
                            else "fp32"),
        v196_replay_capacity=args.replay_capacity,
        v196_optimizer_fused=bool(getattr(args,"v196_fused_adam",False)),
        v196_amp_fp16=bool(getattr(args,"v196_amp_fp16",False)),
        v199_independent_bmm=bool(getattr(args,"v199_independent_bmm",False)),
        v200_flex_baseline=bool(getattr(args,"v200_flex_baseline",False)),
        v207_actor_batchnorm_experiment=bool(getattr(args,"v207_actor_batchnorm",False)),
        v200_snapshot_stride=int(getattr(args,"v200_snapshot_stride",100)),
        fp32_matmul_precision=getattr(args,"fp32_matmul_precision","highest"),
        v197_amp_bf16=bool(getattr(args,"v197_amp_bf16",False)),
        v196_critic_variant=("v199_original_independent_actors_6_bmm_twin_critics" if getattr(args,"v199_independent_bmm",False)
            else "v196_shared_actor_6_bmm_twin_critics" if getattr(args,"v196_batched_critics",False)
            else "six_independent_twin_critics_unchanged"),
        replay_backend=args.replay_backend,
        replay_mmap_dir=str(args.replay_mmap_root/folder.name) if args.replay_backend=="disk_mmap" else None,
        training_command=cmd,tracking_command=track,
        post_training_command=val_cmd,
        post_training_pool_command=pool_cmd,
        post_training_pool_paired=False if pool_cmd else None,
        post_training_pool_valid_for_best_selection=False if pool_cmd else None,
        post_training_pool_total_slots=8192 if pool_cmd else None,
        post_training_pool_gpu_devices=["cuda:0","cuda:1"] if pool_cmd else None,
        post_training_pool_group_size=100 if pool_cmd else None,
        resource_sampling_sec=args.resource_poll_sec,
        tracking_ready_timeout_sec=args.tracking_ready_timeout_sec,
        tracking_finish_timeout_sec=args.tracking_finish_timeout_sec,
        remote_hf_upload_must_succeed=bool(args.strict_hf),
        resource_metrics="all_gpu_peak_observed_vram; process_Linux_peak_RSS",
        fullflow_stages=["training","snapshot_bank_verification",
                         "fixed_seed_val100_all_snapshots",
                         "validation_best_selection","heldout_best_only_test1000"],
        output_dir=str(folder),
    )
    from scripts.gpu.v200_flexible_config import actor_plan_metadata
    info.update(actor_plan_metadata(args))
    return info
def disk_preflight(args):
    check=argparse.Namespace(**vars(args))
    check.execute=False
    canonical.preflight(check)
    if getattr(args,"v196_fast_t4_profile",False) and args.execute:
        import torch
        if getattr(args,'v197_amp_bf16',False) and not torch.cuda.is_bf16_supported():
            raise RuntimeError('V197 BF16 autocast requires BF16-capable CUDA GPU')
        required_cards=2 if args.learner_device=="cuda:1" else 1
        if not torch.cuda.is_available() or torch.cuda.device_count()<required_cards:
            raise RuntimeError("V196 fast T4x2 requires BOTH CUDA GPU0 and GPU1" if required_cards==2 else "V197 single-GPU mode requires CUDA GPU0")
        from scripts.gpu.v196_cuda_compact_replay import compact_bytes
        # V200 can select E512 or E2048; budget uses the ACTUAL world count.
        dtype='fp32' if args.replay_backend=='cuda_compact_fp32' else 'fp16'
        required=compact_bytes(args.replay_capacity,args.envs,553,obs_storage_dtype=dtype)
        free,_=torch.cuda.mem_get_info(torch.device(args.learner_device))
        reserve=int((5.5 if required_cards==1 else 4.0)*1024**3)
        if free<required+reserve:
            raise MemoryError(f"V197 replay cannot fit on {args.learner_device}: need {required/2**30:.3f}GiB replay + {reserve/2**30:.1f}GiB reserve, free {free/2**30:.3f}GiB")
    if not all(canonical.frozen_pin_checks().values()):
        raise RuntimeError("Frozen V157 scenario/learners SHA changed")
    if args.execute and getattr(args,"dual_gpu_pooled_eval",False):
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count()<2:
            raise RuntimeError("--dual-gpu-pooled-eval requires TWO CUDA GPUs before spending training cycles")
    if args.execute:
        path=args.runs_dir
        while not path.exists():path=path.parent
        free=shutil.disk_usage(path).free
        # Single algorithm, ~200 Actor-only snapshots at <=12 MiB each
        # plus final model, logs, temporary state, and 4GiB safety reserve.
        from scripts.gpu.v200_flexible_config import actor_snapshot_count_bound
        expected_snapshots=actor_snapshot_count_bound(int(args.episodes*1000//args.envs+1000),
                                                      int(getattr(args,"v200_snapshot_stride",100)))
        budget=expected_snapshots*12*1024**2+5*1024**3
        if free<budget:
            raise RuntimeError(
                f"V176 Actor bank + margin need >= {budget/1024**3:.1f}GiB free; "
                f"available {free/1024**3:.1f}GiB")
        if args.checkpoint_interval:
            canonical.require_checkpoint_disk_budget(free,
                canonical.full_state_min_free_bytes(replay_capacity=500000,obs_dim=553))
        if args.replay_backend=="disk_mmap":
            from scripts.gpu.v183_disk_mmap_replay import mmap_preflight
            # Reserve 6 GiB for actor snapshots, logs and Kaggle outputs,
            # especially when the replay scratch directory is on the same mount.
            mmap_preflight(capacity=500000,obs_dim=553,
                root=args.replay_mmap_root,other_reserved_bytes=6*1024**3)

def wait_for_tracking_ready(process, sink_status:Path, *, timeout_seconds:float,
                            require_online:bool=False)->dict:
    """Do not spend GPU cycles until the W&B/HF tracker has connected.

    A tracked sink_status.json is written after mirror.connect() completes.
    The new run folder has no stale status from any earlier run.
    """
    deadline=time.monotonic()+timeout_seconds
    while time.monotonic()<deadline:
        code=process.poll()
        if code is not None:
            raise RuntimeError(f"Tracking exited before startup (exit={code})")
        if sink_status.is_file():
            status=json.loads(sink_status.read_text())
            if status.get("wandb") not in ("online","offline","disabled"):
                raise RuntimeError("Invalid Tracking W&B startup status")
            if status.get("hf") not in ("authenticated_dataset","local_zip_only"):
                raise RuntimeError("Invalid Tracking HF startup status")
            if require_online and (status["wandb"]!="online" or
                                   status["hf"]!="authenticated_dataset"):
                raise RuntimeError("Tracking failed to establish required online W&B/HF sinks")
            return status
        time.sleep(min(0.2,max(0.001,deadline-time.monotonic())))
    raise RuntimeError(f"Tracking not ready after {timeout_seconds:g}s")

def cleanup_disk_replay(root:Path,run_folder:Path)->bool:
    """Remove only this completed run's non-resumable scratch replay directory."""
    root=Path(root).resolve()
    target=root/run_folder.name
    if target.is_symlink() or target.parent.resolve()!=root:
        raise ValueError("Unsafe replay scratch cleanup path")
    if not target.exists():
        return False
    if not target.is_dir():
        raise ValueError("Replay scratch is not a directory")
    shutil.rmtree(target)
    return True

def _run_one(args,algorithm:str)->int:
    runid="v176"+uuid.uuid4().hex[:12]
    folder=args.runs_dir/f"v176_{algorithm}_s{args.seed}_{runid}"
    info=plan(args,algorithm,folder,runid)
    if not args.execute:
        print(json.dumps(info,indent=2,allow_nan=False))
        return 0
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"execution_plan.json").write_text(json.dumps(info,indent=2)+"\n")
    env=os.environ.copy()
    env["PYTHONPATH"]=os.pathsep.join((str(ROOT),str(ROOT/"research/zhang_xue/src"),
                                        env.get("PYTHONPATH","")))
    result=folder/"result.json"
    status=dict(run_id=runid,algorithm=algorithm,folder=str(folder),
                training_exit_code=None,post_training_exit_code=None,
                tracking_exit_code=None,fullflow_complete=False)
    with (folder/"training.stdout.log").open("a") as tlog,(
        folder/"tracking.stdout.log").open("a") as mlog,(
        folder/"post_training.stdout.log").open("a") as elog:
        tracker=subprocess.Popen(info["tracking_command"],cwd=ROOT,env=env,
                                 stdout=mlog,stderr=subprocess.STDOUT)
        trainer=None;monitor=None;evaluator=None
        try:
            sink=folder/"result.v157_tracking"/"sink_status.json"
            ready=wait_for_tracking_ready(
                tracker,sink,timeout_seconds=args.tracking_ready_timeout_sec,
                require_online=not args.offline_ok)
            status["tracking_sink_status"]=ready
            trainer=subprocess.Popen(info["training_command"],cwd=ROOT,env=env,
                                     stdout=tlog,stderr=subprocess.STDOUT)
            monitor=ResourceSampler(pid=trainer.pid,result=result,envs=args.envs,
                                    sample_period_sec=args.resource_poll_sec)
            while trainer.poll() is None:
                if tracker.poll() is not None:
                    raise RuntimeError(
                        f"Tracking died while Training was active (exit={tracker.returncode}); "
                        "stopping Trainer to avoid untracked GPU usage")
                try:monitor.sample()
                except (OSError,ValueError,RuntimeError) as exc:
                    (folder/"resource_sampler_errors.log").open("a").write(type(exc).__name__+"\n")
                time.sleep(args.resource_poll_sec)
            status["training_exit_code"]=int(trainer.wait())
            if status["training_exit_code"]:
                raise RuntimeError("Training child nonzero exit")
            if tracker.poll() is not None:
                raise RuntimeError(
                    f"Tracking died at training completion (exit={tracker.returncode})")
            # Continue MAX sampling over BOTH training and validation/test.
            evaluator=subprocess.Popen(info["post_training_command"],cwd=ROOT,env=env,
                                      stdout=elog,stderr=subprocess.STDOUT)
            monitor.pid=evaluator.pid
            monitor.last_t=None
            monitor.last_proc_ticks=None
            monitor.last_cpu=None
            while evaluator.poll() is None:
                if tracker.poll() is not None:
                    raise RuntimeError(
                        f"Tracking died during Validation/Test (exit={tracker.returncode})")
                try:monitor.sample()
                except (OSError,ValueError,RuntimeError) as exc:
                    (folder/"resource_sampler_errors.log").open("a").write(
                        type(exc).__name__+"\n")
                time.sleep(args.resource_poll_sec)
            status["post_training_exit_code"]=int(evaluator.wait())
            if status["post_training_exit_code"]:
                raise RuntimeError("Deferred paired validation / Test1000 failed")
            merged=json.loads(result.read_text())
            if (merged.get("deferred_evaluation",{}).get("status")!="COMPLETE"
                or merged["heldout_evaluation"]["completed_episodes"]!=1000):
                raise RuntimeError("Incomplete held-out Test1000")
            if info.get("post_training_pool_command"):
                pool_path=folder/"result.dual_gpu_pool.json"
                evaluator=subprocess.Popen(info["post_training_pool_command"],cwd=ROOT,env=env,
                                           stdout=elog,stderr=subprocess.STDOUT)
                monitor.pid=evaluator.pid
                monitor.last_t=None;monitor.last_proc_ticks=None;monitor.last_cpu=None
                while evaluator.poll() is None:
                    if tracker.poll() is not None:
                        raise RuntimeError("Tracking died during 2-GPU checkpoint pool")
                    try:monitor.sample()
                    except (OSError,ValueError,RuntimeError) as exc:
                        (folder/"resource_sampler_errors.log").open("a").write(type(exc).__name__+"\n")
                    time.sleep(args.resource_poll_sec)
                if evaluator.wait()!=0:
                    raise RuntimeError("V193 dual-GPU pool diagnostic failed; paired Val100/Test1000 preserved")
                pool=json.loads(pool_path.read_text())
                if (pool.get("status")!="COMPLETE"
                    or pool.get("valid_for_checkpoint_selection") is not False
                    or pool.get("checkpoint_count")!=len(merged["validation_history"])
                    or pool.get("completed_episodes")!=len(merged["validation_history"])*100):
                    raise RuntimeError("Incomplete/unpaired checkpoint pool audit")
                status["dual_gpu_pool_complete"]=True
                status["dual_gpu_pool_checkpoint_count"]=pool["checkpoint_count"]
            (folder/"complete.marker").write_text("COMPLETE Val100 best Test1000 and optional unpaired GPU pool\n")
            status["post_training_stage_complete"]=True
        except Exception as exc:
            status["error_type"]=type(exc).__name__
            status["error"]=str(exc)
        finally:
            if evaluator is not None and evaluator.poll() is None:
                evaluator.terminate();evaluator.wait(timeout=10)
            if trainer is not None and trainer.poll() is None:
                trainer.terminate();trainer.wait(timeout=10)
            if monitor is not None:
                try:monitor.sample()
                except (OSError,ValueError,RuntimeError):pass
                status["resource_peaks"]=monitor.close()
            if status.get("post_training_stage_complete"):
                try:tracker.wait(timeout=args.tracking_finish_timeout_sec)
                except subprocess.TimeoutExpired:
                    status["tracking_timeout"]=True
                    tracker.terminate()
                    try:tracker.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        tracker.kill();tracker.wait(timeout=5)
            else:
                tracker.terminate()
                try:tracker.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    tracker.kill();tracker.wait(timeout=5)
            if args.replay_backend=="disk_mmap":
                # Scratch replay is not a resumable checkpoint. Never include
                # its 12.41 GiB in Kaggle Outputs after trainer exit.
                try:
                    status["replay_scratch_deleted"]=cleanup_disk_replay(
                        args.replay_mmap_root,folder)
                except (OSError,ValueError) as e:
                    status["replay_scratch_cleanup_error"]=type(e).__name__
            status["tracking_exit_code"]=tracker.returncode
            status["fullflow_complete"]=bool(status.get("post_training_stage_complete") and
               status["tracking_exit_code"]==0 and not status.get("tracking_timeout"))
            (folder/"supervisor_result.json").write_text(
                json.dumps(status,indent=2,allow_nan=False)+"\n")
            print(json.dumps(status,indent=2,allow_nan=False),flush=True)
    return 0 if (status["fullflow_complete"] and status["tracking_exit_code"]==0) else 1

def main(argv=None):
    args=parse_args(argv)
    if args.resume_post_training:
        from scripts.gpu.v179_post_recovery import recover
        return recover(args,sys.modules[__name__])
    disk_preflight(args)
    if args.execute:args.runs_dir.mkdir(parents=True,exist_ok=True)
    for alg in (("masac","matd3") if args.algorithm=="both" else (args.algorithm,)):
        rc=_run_one(args,alg)
        if rc:return rc
    return 0

if __name__=="__main__":
    raise SystemExit(main())
