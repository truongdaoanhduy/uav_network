"""V414 extracted unified runner component; original numerical semantics retained."""
from __future__ import annotations
from baselines_clean.unified_e2e_common_v414 import *
from baselines_clean.unified_e2e_training_v414 import run_training_process
from baselines_clean.contact_execution_scope_v421 import require_deferred_contact_mode_v421

def launch_dual_seed_mode(args: argparse.Namespace) -> int:
    """Spawn 2 isolated OS processes (CUDA_VISIBLE_DEVICES=0 and 1, 0 PCIe sync)."""
    require_deferred_contact_mode_v421(args,mode="dual_seed")
    if args.resume_from is not None:
        raise ValueError('Use single_gpu per seed for --resume-from')
    if any(bool(getattr(args,k,False)) for k in
           ('training_fig10_metrics','actor_snapshot_every','training_top20','wandb_online','pre_tanh_reg')):
        raise ValueError('V419 tracking options require the supported single_gpu protocol')
    if (getattr(args,'compress_logs',False) or getattr(args,'hf_log_repo',None)
            or getattr(args,'hf_log_visibility','private')!='private'
            or getattr(args,'hf_upload_interval_s',180.) != 180.
            or getattr(args,'log_archive_bytes',8*1024*1024) != 8*1024*1024):
        raise ValueError('Compressed logging/HF options require the supported single_gpu protocol')
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError(
            f"--mode dual_seed requires >=2 CUDA GPUs, found "
            f"{torch.cuda.device_count() if torch.cuda.is_available() else 0}."
        )

    base_cmd = [
        sys.executable,
        str(_THIS_DIR / "unified_e2e_train_eval_2xt4.py"),
        "--algo",
        args.algo,
        "--xy-geometry",
        args.xy_geometry,
        "--reward-mode",
        args.reward_mode,
        "--share-param" if args.share_param else "--independent-param",
        "--num-envs",
        str(args.num_envs),
        "--replay-steps-per-env",
        str(args.replay_steps_per_env),
        "--boundary-capacity",
        str(args.boundary_capacity),
        "--batch-size",
        str(args.batch_size),
        "--utd",
        str(args.utd),
        "--tau",
        str(args.tau),
        "--outer-steps",
        str(args.outer_steps),
        "--warmup-outer-steps",
        str(args.warmup_outer_steps),
        "--horizon",
        str(args.horizon),
        "--obs-dim",
        str(args.obs_dim),
        "--cont-dim",
        str(args.cont_dim),
        "--disc-dim",
        str(args.disc_dim),
        "--eval-envs",
        str(args.eval_envs),
        "--eval-interval",
        str(args.eval_interval),
        "--eval-horizon",
        str(args.eval_horizon),
        "--eval-tail-silent-steps",
        str(args.eval_tail_silent_steps),
        "--log-interval",
        str(args.log_interval),
        "--checkpoint-interval",
        str(args.checkpoint_interval),
        "--mode",
        "single_gpu",
        "--device",
        "cuda:0",
    ]
    if args.compile:
        base_cmd.append("--compile")
    if args.strict_host_checks:
        base_cmd.append("--strict-host-checks")
    if args.replay_capacity is not None:
        base_cmd.extend(["--replay-capacity", str(args.replay_capacity)])
    if args.save_full_checkpoint:
        base_cmd.append("--save-full-checkpoint")
    if args.self_test:
        base_cmd.append("--self-test")
    elif args.use_warp_world:
        base_cmd.append("--use-warp-world")
    else:
        base_cmd.append("--synthetic-self-test")

    seeds = [int(args.seed), int(args.seed2)]
    procs = []
    for gpu_idx, seed in enumerate(seeds):
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        cmd = base_cmd + ["--seed", str(seed)]
        if args.checkpoint_dir is not None:
            cmd.extend(["--checkpoint-dir", str(Path(args.checkpoint_dir)/f'seed{seed}')])
        print(f"[Mode A dual_seed] Launching GPU {gpu_idx} ({args.algo}, seed={seed})", flush=True)
        procs.append(subprocess.Popen(cmd, env=env_vars))

    rcs = [p.wait() for p in procs]
    return 0 if all(rc == 0 for rc in rcs) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified End-to-End Kaggle 2xT4 FP32 Training & Vectorized Eval Runner"
    )
    p.add_argument("--algo", choices=ALL_ALGOS, default="matd3")
    p.add_argument("--xy-geometry", choices=("radial_disk", "box"), default="radial_disk")
    p.add_argument("--reward-mode", type=str, default="auto")
    p.add_argument("--contact-rule",choices=("v420","v421_closed"),default="v420")

    param_grp = p.add_mutually_exclusive_group()
    param_grp.add_argument("--share-param", dest="share_param", action="store_true", default=True)
    param_grp.add_argument("--independent-param", dest="share_param", action="store_false")

    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--replay-steps-per-env", type=int, default=977)
    p.add_argument(
        "--replay-capacity", type=int, default=None,
        help="Requested transition capacity across all environments; rounded UP to E*T slots (e.g. 1M/E1024 => T977).",
    )
    p.add_argument("--boundary-capacity",type=int,default=0,
        help="0: retain terminal/truncated next states for every replay slot; positive: explicit legacy ring size")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--utd", type=int, default=2)
    p.add_argument("--tau", type=float, default=0.005,
        help="Polyak target-network coefficient, (0,1]; independent of UTD and Gumbel tau.")
    p.add_argument("--pre-tanh-reg",type=float,default=0.,help="Opt-in MATD3 pre-tanh L2 loss coefficient")
    p.add_argument("--outer-steps", type=int, default=200)
    p.add_argument("--warmup-outer-steps", type=int, default=4)
    p.add_argument("--horizon", type=int, default=1000)
    p.add_argument("--obs-dim", type=int, default=91)
    p.add_argument("--cont-dim", type=int, default=5)
    p.add_argument("--disc-dim", type=int, default=8)

    p.add_argument("--eval-envs", type=int, default=256)
    p.add_argument("--eval-interval", type=int, default=50)
    p.add_argument("--eval-horizon", type=int, default=200)
    p.add_argument("--eval-tail-silent-steps", type=int, default=0,
        help="V418 Warp evaluation runs the full policy episode; must be 0.")
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--training-fig10-metrics", action="store_true", default=False,
                   help="Track four completed-episode Zhang Fig10/GCS metrics in JSONL; real Warp C3 only.")

    p.add_argument(
        "--mode",
        choices=("dual_seed", "train_plus_async_eval", "single_gpu"),
        default="single_gpu",
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--eval-device", type=str, default="cuda:1")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--seed2", type=int, default=45)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--strict-host-checks", action="store_true", default=False)

    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--checkpoint-interval", type=int, default=0)
    p.add_argument("--actor-snapshot-every", type=int, default=0,
                   help="Immutable actor-only snapshots every N vector steps, plus 0 and final; deferred Val100/Test1000.")
    p.add_argument("--training-top20", action="store_true", default=False,
                   help="Keep best 20 training-window Actor candidates using six GCS/mission/network metrics; selection-only.")
    p.add_argument("--top20-min-episodes", type=int, default=8,
                   help="Minimum completed episodes in a training log window before Top20 consideration.")
    p.add_argument('--compress-logs',action='store_true')
    p.add_argument('--hf-log-repo',default=None,help='HF dataset for compressed logs')
    p.add_argument('--hf-log-visibility',choices=('private','public'),default='private',
                   help='Public makes archived records readable by everyone; explicit opt-in required')
    p.add_argument('--hf-upload-interval-s',type=float,default=180.)
    p.add_argument('--log-archive-bytes',type=int,default=8*1024*1024)
    p.add_argument("--wandb-online", action="store_true", default=False,
                   help="Opt-in W&B three panel sections, only numeric scalars (never console/raw logs/files).")
    p.add_argument("--wandb-project", type=str, default="uav-v419")
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--wandb-mode", choices=("online","offline"),default="online",
                   help="W&B online default when opted in; offline permits local-only SDK rehearsal.")
    p.add_argument("--save-full-checkpoint", action="store_true", default=False)
    p.add_argument("--resume-from", type=Path, default=None)

    world_group = p.add_mutually_exclusive_group()
    world_group.add_argument(
        "--use-warp-world",
        dest="use_warp_world",
        action="store_true",
        default=True,
        help="Use real V394 Neighbor82 Warp simulator (production default).",
    )
    world_group.add_argument(
        "--synthetic-self-test",
        dest="use_warp_world",
        action="store_false",
        help="Synthetic environment for correctness smoke ONLY.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run fast smoke benchmark using SyntheticNeighbor82Env.",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.hf_log_visibility=='public' and not args.hf_log_repo:
        parser.error('--hf-log-visibility public requires --hf-log-repo')

    if not math.isfinite(args.pre_tanh_reg) or args.pre_tanh_reg<0:
        parser.error("--pre-tanh-reg must be finite and nonnegative")
    if args.pre_tanh_reg>0 and (args.algo!="matd3" or args.mode!="single_gpu"):
        parser.error("--pre-tanh-reg experiment supports MATD3 single_gpu")
    if int(args.num_envs) <= 0:
        parser.error("--num-envs must be positive")
    if not math.isfinite(float(args.tau)) or not (0.0 < float(args.tau) <= 1.0):
        parser.error("--tau must be finite and in (0, 1]")
    if args.use_warp_world and (
        args.disc_dim != DISC_DIM_DEFAULT
        or args.cont_dim not in (4, 5)
        or args.obs_dim not in ((91,92) if args.cont_dim == 5 else (90,))
    ):
        parser.error("Neighbor82 with learned ACK supports default obs91/cont5/disc8 "
                     "or explicitly versioned obs92/cont5/disc8. Legacy fixed-ACK uses obs90/cont4.")
    if args.replay_capacity is not None:
        if int(args.replay_capacity) <= 0:
            parser.error("--replay-capacity must be positive")
        # Ceil division is essential: 1,000,000/1024 = 977 time rows, not 976.
        args.replay_steps_per_env = (
            int(args.replay_capacity) + int(args.num_envs) - 1
        ) // int(args.num_envs)
    if int(args.replay_steps_per_env) < 2:
        parser.error("Replay needs at least 2 time slots per environment")

    if args.self_test:
        args.use_warp_world = False
        if not torch.cuda.is_available():
            args.mode = "single_gpu"
            args.device = "cpu"
            args.num_envs = min(args.num_envs, 64)
            args.replay_steps_per_env = min(args.replay_steps_per_env, 32)
            args.batch_size = min(args.batch_size, 128)
            args.eval_envs = min(args.eval_envs, 32)
        args.outer_steps = min(args.outer_steps, 12)
        args.warmup_outer_steps = min(args.warmup_outer_steps, 2)
        args.eval_interval = min(args.eval_interval, 6)
        args.eval_horizon = min(args.eval_horizon, 24)
        args.horizon = min(args.horizon, 40)
        args.log_interval = min(args.log_interval, 4)

    if getattr(args,"contact_rule","v420")=="v421_closed" and not args.use_warp_world:
        parser.error("V421 closed contact requires a Warp world")
    try:require_deferred_contact_mode_v421(args)
    except ValueError as exc:parser.error(str(exc))
    if args.wandb_online and (not args.training_fig10_metrics or args.checkpoint_dir is None
                              or args.mode!='single_gpu' or not args.use_warp_world):
        parser.error("W&B V419 3-section plots require real Warp single_gpu + six training metrics + checkpoint dir")
    if args.top20_min_episodes < 1:
        parser.error("--top20-min-episodes must be >= 1")
    if args.training_top20 and (not args.actor_snapshot_every or not args.training_fig10_metrics):
        parser.error("--training-top20 requires Actor snapshot bank and six training metrics")
    if args.actor_snapshot_every < 0:
        parser.error("--actor-snapshot-every must be nonnegative")
    if args.actor_snapshot_every and (args.seed != 44 or args.mode != 'single_gpu'
                                      or not args.use_warp_world or args.checkpoint_dir is None):
        parser.error("Actor snapshot requires seed44, single_gpu, real Warp world, --checkpoint-dir")
    if args.training_fig10_metrics and args.mode != 'single_gpu':
        parser.error("--training-fig10-metrics currently supports --mode single_gpu only")
    if args.training_fig10_metrics and not args.use_warp_world:
        parser.error("--training-fig10-metrics requires real Warp world")
    if args.training_fig10_metrics and args.checkpoint_dir is None:
        parser.error("--training-fig10-metrics requires --checkpoint-dir for lossless episode logging")
    if not args.use_warp_world and not args.self_test:
        parser.error("Synthetic environment requires --self-test.")
    if args.use_warp_world and args.eval_tail_silent_steps != 0:
        parser.error("V418 Warp evaluation requires --eval-tail-silent-steps 0")

    if args.mode == "dual_seed":
        if args.resume_from is not None:
            parser.error("Use single_gpu per seed for --resume-from; one session cannot resume two seeds")
        return launch_dual_seed_mode(args)

    async_dev = args.eval_device if args.mode == "train_plus_async_eval" else None
    if async_dev is not None and (not torch.cuda.is_available() or torch.cuda.device_count() < 2):
        raise RuntimeError("--mode train_plus_async_eval requires >=2 CUDA GPUs.")

    summary = run_training_process(
        args,
        train_device_str=args.device,
        seed=args.seed,
        async_eval_device_str=async_dev,
    )
    print(json.dumps(summary.__dict__, indent=2), flush=True)
    return 0
