from __future__ import annotations
import argparse
from pathlib import Path
import math

def parse_and_validate_args(ROOT: Path, description: str):
    __doc__ = description
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["matd3", "masac"], required=True)
    parser.add_argument("--scenario", type=Path, default=ROOT / "research/zhang_xue/configs/scenario_v77_nfz_multi_1km.yaml")
    parser.add_argument("--learner-config", type=Path, default=ROOT / "configs/learners/v81_matd3_masac_stable.yaml")
    parser.add_argument("--scenario-set", action="append", default=[])
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--strict-braking-terminate", action="store_true")
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-starts", type=int, default=131072)
    parser.add_argument("--replay-capacity", type=int, default=500_000)
    parser.add_argument("--replay-device", choices=["cpu"], default="cpu", help="V141 replay CPU-only")
    parser.add_argument("--compact-replay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-networks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-mode", choices=["default","reduce-overhead","max-autotune"], default="default")
    parser.add_argument("--lr-schedule", choices=["constant","flashsac_cosine"], default="flashsac_cosine")
    parser.add_argument("--lr-peak", type=float, default=0.0003)
    parser.add_argument("--lr-end", type=float, default=0.00015)
    parser.add_argument("--replay-action-mode", choices=["raw", "raw_penalized", "executed", "dual"], default="raw")
    parser.add_argument("--baseline-mode", choices=["hybrid", "canonical_continuous"], default="hybrid")
    parser.add_argument("--v147-inactive-agent-mask", action="store_true", help="Prior V147 mask variant, for comparison only")
    parser.add_argument("--v149-per-agent-alpha", action="store_true",
                        help="Experimental V149 MASAC variant with true per-UAV Adam bias correction")
    parser.add_argument("--save-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=0,
                        help="Periodic atomic latest model + full-state resumable snapshot in vector steps; 0=off")
    parser.add_argument("--state-checkpoint", type=Path, default=None,
                        help="Full state bundle path; default derived from --save-checkpoint")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from an entire P02 state bundle; model-only checkpoint rejected")
    parser.add_argument("--eval-interval", type=int, default=0,
                        help="Validation evaluation every N vector steps; 0=off; never use final heldout for model selection")
    parser.add_argument("--save-validation-snapshots", action="store_true",
                        help="Opt-in immutable model checkpoint at each deterministic validation event; can consume much disk")
    parser.add_argument("--forensic-optimizer-log", action="store_true",
                        help="Opt-in full lossless update metrics JSONL for HF forensics")
    parser.add_argument("--forensic-reward-log", action="store_true",
                        help="Opt-in per-vector-step reward aggregates; small GPU readback overhead")
    parser.add_argument("--validation-episodes", type=int, default=4)
    parser.add_argument("--validation-seed", type=int, default=None)
    parser.add_argument("--uniform-warmup", "--uniform-warmup-transitions",
                        type=int, default=0, dest="uniform_warmup_transitions",
                        help="Opt-in TD3 reference Uniform[-1,1] random action collection in true transitions (NOT vector steps)")
    parser.add_argument("--eval-episodes", type=int, default=0)
    parser.add_argument("--eval-seed", type=int, default=None)
    parser.add_argument("--shield-penalty-lambda", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--allow-no-updates", action="store_true")
    parser.add_argument("--world-device", default="cuda:0")
    parser.add_argument("--learner-device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--allow-experimental-physics", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.validation_seed is None: args.validation_seed = args.seed + 100_000
    if args.eval_seed is None: args.eval_seed = args.seed + 200_000
    if args.validation_seed == args.eval_seed or args.validation_seed == args.seed or args.eval_seed == args.seed:
        parser.error("V147: training/validation/test seeds must be pairwise distinct")
    if args.v149_per_agent_alpha:
        if args.algorithm != "masac" or args.baseline_mode != "canonical_continuous" or args.v147_inactive_agent_mask:
            parser.error("V149 alpha masking is opt-in MASAC/canonical only; cannot combine V147 variant")
    if args.v147_inactive_agent_mask and args.baseline_mode != "canonical_continuous":
        parser.error("V147 inactive-agent masking only applies to canonical_continuous")
    if args.replay_capacity != 500_000:
        parser.error("V145 requires exactly 500,000 CPU replay transitions")
    if not args.compact_replay:
        parser.error("V141 requires exact FP32 derived-state replay")
    if min(args.checkpoint_interval, args.eval_interval, args.uniform_warmup_transitions) < 0:
        parser.error("P02 intervals and uniform warmup transitions must be non-negative")
    if args.checkpoint_interval and args.save_checkpoint is None:
        parser.error("P02 periodic checkpointing requires --save-checkpoint for model and full state")
    if args.resume and not args.checkpoint_interval:
        parser.error("P02 resume requires --checkpoint-interval to continue saving full state")
    if args.save_validation_snapshots and not args.eval_interval:
        parser.error("--save-validation-snapshots requires --eval-interval > 0")
    if args.eval_interval:
        if args.validation_episodes < 1 or args.validation_seed in (args.seed,args.eval_seed):
            parser.error("P02 validation must use positive episodes and a distinct seed from training and heldout")
        if args.save_checkpoint is None:
            parser.error("P02 periodic validation / best.pt requires --save-checkpoint")
    if args.uniform_warmup_transitions and (
        args.algorithm!="matd3" or args.baseline_mode!="canonical_continuous"
    ):
        parser.error("P02 uniform exploration only supported as opt-in canonical MATD3 collection ablation")
    if args.uniform_warmup_transitions:
        # All envs enter warmup in whole vector steps; never update while those
        # uniformly random rows are still being collected.
        required_steps=(args.uniform_warmup_transitions+args.envs-1)//args.envs
        if required_steps*args.envs > args.learning_starts:
            parser.error("--uniform-warmup must finish before --learning-starts (rounded up to whole env vectors)")
    if args.save_checkpoint and args.state_checkpoint is None:
        args.state_checkpoint=args.save_checkpoint.with_name(args.save_checkpoint.stem+".resume.pt")
    if args.resume and args.state_checkpoint and args.resume.resolve()==args.save_checkpoint.resolve():
        parser.error("P02 --resume requires a full state bundle, not model-only save path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if (args.output.exists() or args.output.with_suffix(".progress.jsonl").exists()
            or args.output.with_suffix(".validation.jsonl").exists()
            or args.output.with_suffix(".optimizer.jsonl").exists()
            or args.output.with_suffix(".reward.jsonl").exists()):
        parser.error("output or progress or validation already exists; choose a fresh output path")
    return args
