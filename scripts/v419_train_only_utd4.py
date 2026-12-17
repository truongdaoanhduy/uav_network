#!/usr/bin/env python3
"""V419 train-only profile: E1024/B2048/replay1M/UTD4/Polyak tau=0.01.

Pins the new optimizer/target-network experiment contract without changing
V419's locked world, physics, RF/MAC, reward or network architecture. Earlier
exact-resume checkpoint digests may not match changed training infrastructure.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "baselines_clean" / "unified_e2e_train_eval_2xt4.py"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V419 frozen-scene training ONLY: E1024/B2048/R1M/UTD4 (eval/test off)")
    p.add_argument("--algo", choices=("matd3", "masac"), default="matd3")
    p.add_argument("--pre-tanh-reg",type=float,default=0.)
    p.add_argument("--outer-steps", type=int, required=True,
                   help="Number of vector environment steps; NOT completed episodes.")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--contact-rule",choices=("v420","v421_closed"),default="v420")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--actor-snapshot-every", type=int, default=150,
                   help="Actor-only immutable checkpoint spacing in VECTOR steps (150 default).")
    p.add_argument("--top20-min-episodes", type=int, default=8,
                   help="Minimum completed episodes per training metrics window for Top20 consideration.")
    p.add_argument('--compress-logs',action='store_true',help='Rotate durable Zstd/Parquet log shards')
    p.add_argument('--hf-log-repo',default=None,help='HF dataset receiving compressed logs')
    p.add_argument('--hf-log-visibility',choices=('private','public'),default='private')
    p.add_argument('--hf-upload-interval-s',type=float,default=180.)
    p.add_argument('--log-archive-bytes',type=int,default=8*1024*1024)
    p.add_argument("--wandb-online", action="store_true", default=False,
                   help="Opt-in one W&B run with Training/Evaluation/Test plot sections; no raw logs.")
    p.add_argument("--wandb-project", type=str, default="uav-v419")
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--wandb-mode", choices=("online","offline"),default="online")
    p.add_argument("--checkpoint-interval", type=int, default=0,
                   help="Full-session rolling checkpoint period; 0 disables periodic saves.")
    p.add_argument("--save-full-checkpoint", action="store_true",
                   help="Save complete replay + world state at the end; requires host RAM/disk.")
    p.add_argument("--resume-from", type=Path, default=None,
                   help="Exact full-session checkpoint from the same V419 experiment contract.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print resolved command and effective profile; do not import Torch or train.")
    return p


def make_command(args: argparse.Namespace) -> list[str]:
    import math
    if getattr(args,'hf_log_visibility','private')=='public' and not args.hf_log_repo:
        raise ValueError('--hf-log-visibility public requires --hf-log-repo')
    if not math.isfinite(args.pre_tanh_reg) or args.pre_tanh_reg<0:
        raise ValueError("--pre-tanh-reg must be finite and nonnegative")
    if args.pre_tanh_reg>0 and args.algo!="matd3":raise ValueError("--pre-tanh-reg experiment requires MATD3")
    if args.hf_upload_interval_s < 1 or args.log_archive_bytes < 1:
        raise ValueError('Log archive size and upload interval must be positive')
    if args.outer_steps < 1:
        raise ValueError("--outer-steps must be positive")
    if args.log_interval < 1:
        raise ValueError("--log-interval must be positive")
    if args.checkpoint_interval < 0:
        raise ValueError("--checkpoint-interval cannot be negative")
    if args.top20_min_episodes < 1:
        raise ValueError("--top20-min-episodes must be >= 1")
    if args.actor_snapshot_every == 0:
        raise ValueError("V419 Top20 requires periodic actor snapshot bank")
    if args.actor_snapshot_every < 0:
        raise ValueError("--actor-snapshot-every must be nonnegative")
    if args.actor_snapshot_every and args.seed != 44:
        raise ValueError("Actor150/Val100/Test1000 frozen flow uses training seed 44")
    out_dir = (args.checkpoint_dir or (ROOT / "outputs" / "v419_train_only" / f"{args.algo}_seed{args.seed}"))
    out_dir = out_dir.expanduser().resolve()
    cmd = [
        sys.executable, str(RUNNER),
        "--algo", args.algo,
        "--mode", "single_gpu", "--device", args.device,
        "--seed", str(args.seed),
        "--num-envs", "1024", "--replay-capacity", "1000000",
        "--boundary-capacity", "0",
        "--batch-size", "2048", "--utd", "4", "--tau", "0.01",
        "--outer-steps", str(args.outer_steps), "--warmup-outer-steps", "4",
        "--horizon", "1000", "--obs-dim", "91", "--cont-dim", "5", "--disc-dim", "8",
        "--reward-mode", "auto", "--xy-geometry", "radial_disk", "--share-param", "--use-warp-world",
        "--eval-envs", "0", "--eval-interval", "0", "--eval-tail-silent-steps", "0",
        "--log-interval", str(args.log_interval), "--training-fig10-metrics",
        "--training-top20", "--top20-min-episodes", str(args.top20_min_episodes),
        "--checkpoint-dir", str(out_dir),
        "--checkpoint-interval", str(args.checkpoint_interval),
        "--actor-snapshot-every", str(args.actor_snapshot_every),
    ]
    if getattr(args,"contact_rule","v420")!="v420":cmd.extend(["--contact-rule",args.contact_rule])
    if args.pre_tanh_reg>0:cmd.extend(['--pre-tanh-reg',str(args.pre_tanh_reg)])
    if args.compress_logs:cmd.append('--compress-logs')
    if args.hf_log_repo:cmd.extend(['--hf-log-repo',args.hf_log_repo,
                                 '--hf-log-visibility',getattr(args,'hf_log_visibility','private')])
    if args.compress_logs or args.hf_log_repo:
        cmd.extend(['--hf-upload-interval-s',str(args.hf_upload_interval_s),
                    '--log-archive-bytes',str(args.log_archive_bytes)])
    if args.wandb_online:
        cmd.extend(["--wandb-online", "--wandb-project", args.wandb_project,
                    "--wandb-mode", args.wandb_mode])
        if args.wandb_entity:cmd.extend(["--wandb-entity",args.wandb_entity])
    if args.save_full_checkpoint:
        cmd.append("--save-full-checkpoint")
    if args.resume_from is not None:
        cmd.extend(["--resume-from", str(args.resume_from.expanduser().resolve())])
    return cmd


def run_profile(args: argparse.Namespace) -> int:
    try:
        cmd = make_command(args)
    except ValueError as exc:
        build_parser().error(str(exc))
    if args.dry_run:
        print(json.dumps({
            "profile": ("V421_CLOSED_CONTACT_LOSSLESS_R1M" if getattr(args,"contact_rule","v420")=="v421_closed" else
                        "V420_MATD3_PRETANH_EXPERIMENT" if args.pre_tanh_reg>0 else
                        "V419_train_only_E1024_B2048_R1M_UTD4_TAU0p01"),
            "polyak_tau": 0.01,
            "contact_rule": getattr(args,"contact_rule","v420"),
            "actor_pre_tanh_regularization":float(args.pre_tanh_reg),
            "requested_replay_capacity": 1_000_000,
            "allocated_replay_capacity": 977 * 1024,
            "boundary_storage_capacity": 977 * 1024,
            "boundary_storage_mode": "full_live_replay",
            "reward_normalization": "unchanged; no RewardNormalizer applied in active V419 agent path",
            "eval_enabled": False,
            "test_enabled": False,
            "training_fig10_metrics": True,
            "actor_snapshot_stride_vector_steps": int(args.actor_snapshot_every),
            "training_top20_checkpoints": 20,
            "top20_min_completed_episodes_per_window": int(args.top20_min_episodes),
            "top20_visibility": "selection_only_not_convergence_plots",
            "compressed_logging_enabled": bool(args.compress_logs or args.hf_log_repo),
            "hf_log_repo": args.hf_log_repo,
            "hf_log_visibility": getattr(args,'hf_log_visibility','private'),
            "wandb_three_sections_enabled": bool(args.wandb_online),
            "wandb_plot_only": True,
            "wandb_sections": ["Training", "Evaluation", "Test"],
            "deferred_validation_episodes_per_actor": 100,
            "deferred_final_heldout_test_episodes": 1000,
            "training_seed": int(args.seed),
            "command": cmd,
        }, ensure_ascii=False, indent=2))
        return 0
    env = os.environ.copy()
    deps = [str(ROOT), str(ROOT / "research" / "zhang_xue" / "src"),
            str(ROOT / "baselines" / "matd3_masac" / "src")]
    env["PYTHONPATH"] = os.pathsep.join(deps + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    return run_profile(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
