"""V414 extracted unified runner component; original numerical semantics retained."""
from __future__ import annotations
from baselines_clean.unified_e2e_common_v414 import *
from baselines_clean.unified_e2e_training_v414 import run_training_process

def launch_dual_seed_mode(args: argparse.Namespace) -> int:
    """Spawn 2 isolated OS processes (CUDA_VISIBLE_DEVICES=0 and 1, 0 PCIe sync)."""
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
    if args.checkpoint_dir is not None:
        base_cmd.extend(["--checkpoint-dir", str(args.checkpoint_dir)])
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

    param_grp = p.add_mutually_exclusive_group()
    param_grp.add_argument("--share-param", dest="share_param", action="store_true", default=True)
    param_grp.add_argument("--independent-param", dest="share_param", action="store_false")

    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--replay-steps-per-env", type=int, default=977)
    p.add_argument(
        "--replay-capacity", type=int, default=None,
        help="Requested transition capacity across all environments; rounded UP to E*T slots (e.g. 1M/E1024 => T977).",
    )
    p.add_argument("--boundary-capacity", type=int, default=32768)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--utd", type=int, default=2)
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

    if int(args.num_envs) <= 0:
        parser.error("--num-envs must be positive")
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

    if not args.use_warp_world and not args.self_test:
        parser.error("Synthetic environment requires --self-test.")
    if args.use_warp_world and args.eval_tail_silent_steps != 0:
        parser.error("V418 Warp evaluation requires --eval-tail-silent-steps 0")

    if args.mode == "dual_seed":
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
