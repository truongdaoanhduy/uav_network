from __future__ import annotations
import argparse
from pathlib import Path
import math

def parse_and_validate_args(ROOT: Path, description: str):
    __doc__ = description
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["matd3", "masac"], required=True)
    parser.add_argument("--scenario", type=Path, default=ROOT / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml")
    parser.add_argument("--learner-config", type=Path, default=ROOT / "configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml")
    parser.add_argument("--scenario-set", action="append", default=[])
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=None, help="Optional MAX vector steps; auto-derived from completed episode budget")
    parser.add_argument("--episodes", type=int, default=20000, help="TARGET actual completed training episodes (not vector steps)")
    parser.add_argument("--episode-steps", type=int, default=None, help="Maximum steps PER episode; default is read from scenario YAML (V103: 900)")
    parser.add_argument("--validation-every-episodes", type=int, default=1000, help="Run held-out validation after each N completed TRAINING episodes")
    parser.add_argument("--deferred-actor-every-vector-steps", type=int, default=0,
                        help="V176 opt-in immutable actor-only snapshots; Val happens after training")
    parser.add_argument("--deferred-actor-dir", type=Path, default=None,
                        help="New empty actor-only checkpoint bank directory for deferred validation")
    parser.add_argument("--keep-model-snapshots", type=int, default=3, help="BenchMARL-like retention; independent best/latest/final files")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--episode-raw-logging", action=argparse.BooleanOptionalAction, default=False,
                        help="V190: persist every completed-episode row (HF) and true 32/64/128 aggregate windows (W&B)")
    parser.add_argument("--episode-window-sizes", default="32,64,128",
                        help="Unique positive episode window sizes; raw logs allow offline reaggregation")
    parser.add_argument("--horizon", type=int, default=None, help=argparse.SUPPRESS)  # deprecated input, never a separate step length
    parser.add_argument("--strict-braking-terminate", action="store_true")
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-starts", type=int, default=131072)
    parser.add_argument("--replay-capacity", type=int, default=500_000)
    parser.add_argument("--replay-device", choices=["cpu"], default="cpu", help="V141 replay CPU-only")
    parser.add_argument("--replay-backend", choices=("cpu_ram","disk_mmap","cuda_compact_fp16","cuda_compact_fp32"), default="cpu_ram", help="V183 opt-in exact-FP32 disk mmap replay; default RAM unchanged")
    parser.add_argument("--replay-mmap-dir", type=Path, default=None, help="Exclusive run-specific scratch dir on a disk with sufficient capacity")
    parser.add_argument("--v197-single-gpu-compact",action="store_true",
                        help="V197 opt-in R524288 CUDA0 shared world/learner on 12GiB Vast")
    parser.add_argument("--fast-t4-profile",action="store_true",
                        help="V196 opt-in E1024/B2048/R1024000 GPU1 FP16 successor replay")
    parser.add_argument("--fused-adam",action="store_true",
                        help="V196 opt-in CUDA fused Adam (fresh actor/critics only)")
    parser.add_argument("--independent-bmm",action="store_true",help="V199 independent actors/critics, vectorized GEMM only")
    parser.add_argument("--v200-flex-baseline",action="store_true",help="Opt-in 11k/20k safe experimental GPU budget sweep")
    parser.add_argument("--v209-matd3-actor-lr",type=float,choices=(0.0003,0.0001,0.00005),default=None,
                        help="Opt-in V209: adjust MATD3 actor Adam LR only, critic LR untouched")
    parser.add_argument("--v209-matd3-policy-delay",type=int,choices=(2,4),default=None,
                        help="Opt-in V209: textbook TD3 policy delay (2 or 4); no new loss")
    parser.add_argument("--v213-matd3-pre-tanh-reg", action="store_true",
                        help="V213 only: Ackermann MATD3 1e-3 pre-tanh logit L2 actor loss; NOT canonical baseline")
    parser.add_argument("--v211-observation-transform",choices=("raw","map_affine","reference_center","semantic_minmax","semantic_centered"),default="raw",
                        help="V211 experimental fixed invertible observation wrapper, both MATD3/MASAC and eval")
    parser.add_argument("--fp32-matmul-precision",choices=("highest","high"),default="highest",help="highest=IEEE FP32; high=opt-in TF32")
    parser.add_argument("--batched-critics",action="store_true",
                        help="V196 BMM batched six independent centralized critics + alive masking")
    parser.add_argument("--amp-bf16",action="store_true",help="V197 opt-in BF16 critic GEMMs on supported CUDA; no FP16 GradScaler")
    parser.add_argument("--amp-fp16",action="store_true",
                        help="V196 AMP FP16 critic BMM GEMM with GradScaler, CUDA only")
    parser.add_argument("--compact-replay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-networks", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--compile-mode", choices=["default","reduce-overhead","max-autotune"], default="default")
    parser.add_argument("--lr-schedule", choices=["constant","flashsac_cosine"], default="flashsac_cosine")
    parser.add_argument("--lr-peak", type=float, default=0.0003)
    parser.add_argument("--lr-end", type=float, default=0.00015)
    parser.add_argument("--replay-action-mode", choices=["raw", "raw_penalized", "executed", "dual"], default="raw")
    parser.add_argument("--baseline-mode", choices=["hybrid", "canonical_continuous"], default="canonical_continuous")
    parser.add_argument("--v147-inactive-agent-mask", action="store_true", help="Prior V147 mask variant, for comparison only")
    parser.add_argument("--share-actor-parameters", action="store_true", help="V192 opt-in one actor/Adam across 6 UAVs (CTDE); separate experiment")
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
    parser.add_argument("--save-validation-snapshots", action=argparse.BooleanOptionalAction, default=True,
                        help="Opt-in immutable model checkpoint at each deterministic validation event; can consume much disk")
    parser.add_argument("--forensic-optimizer-log", action=argparse.BooleanOptionalAction, default=True,
                        help="Opt-in full lossless update metrics JSONL for HF forensics")
    parser.add_argument("--forensic-reward-log", action=argparse.BooleanOptionalAction, default=True,
                        help="Opt-in per-vector-step reward aggregates; small GPU readback overhead")
    parser.add_argument("--validation-episodes", type=int, default=100)
    parser.add_argument("--validation-seed", type=int, default=None)
    parser.add_argument("--uniform-warmup", "--uniform-warmup-transitions",
                        type=int, default=0, dest="uniform_warmup_transitions",
                        help="Opt-in TD3 reference Uniform[-1,1] random action collection in true transitions (NOT vector steps)")
    parser.add_argument("--eval-episodes", type=int, default=1000)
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
    if args.v211_observation_transform!='raw':
        if (args.algorithm not in ('matd3','masac') or args.baseline_mode!='canonical_continuous'
                or args.resume is not None or not args.v200_flex_baseline
                or args.amp_fp16 or args.amp_bf16 or args.lr_schedule!='constant'):
            parser.error('V211 wrapper requires fresh canonical FP32 fixed-LR experimental baseline')
    if args.v213_matd3_pre_tanh_reg:
        if (args.algorithm!="matd3" or args.baseline_mode!="canonical_continuous"
                or not args.independent_bmm or args.share_actor_parameters or args.resume is not None
                or args.amp_fp16 or args.amp_bf16 or args.v211_observation_transform!="raw"
                or args.lr_schedule!="constant"):
            parser.error("V213 MATD3 pre-tanh regularizer requires a fresh independent BMM canonical FP32 raw fixed-LR run")
    if args.v209_matd3_actor_lr is not None or args.v209_matd3_policy_delay is not None:
        if (args.algorithm != "matd3" or args.baseline_mode != "canonical_continuous"
                or args.resume is not None or args.lr_schedule != "constant"
                or not args.fast_t4_profile or not args.v200_flex_baseline
                or args.fused_adam or args.amp_fp16 or args.amp_bf16):
            parser.error("V209 MATD3 hparams require a fresh canonical FP32 constant-LR fast baseline run")
    if (args.episodes < 1 or args.envs < 1 or args.log_interval < 1
            or (args.episode_steps is not None and args.episode_steps < 1)):
        parser.error("Episodes, episode-steps, envs and log-interval must be positive")
    if args.episode_raw_logging:
        from scripts.gpu.v190_episode_observability import windows_from_string
        try:args.episode_window_sizes_parsed=windows_from_string(args.episode_window_sizes)
        except ValueError as exc:parser.error(str(exc))
        if args.resume is not None:
            parser.error("V190 lossless episode logging requires a fresh run (resume not supported)")
    if args.validation_every_episodes < 0 or args.keep_model_snapshots < 1:
        parser.error("Invalid validation cadence or snapshot retention")
    if args.eval_interval:
        parser.error("V151 uses --validation-every-episodes (actual completed episodes), not --eval-interval")
    if args.deferred_actor_every_vector_steps < 0:
        parser.error("Invalid actor snapshot vector-step interval")
    if bool(args.deferred_actor_every_vector_steps) != bool(args.deferred_actor_dir):
        parser.error("Deferred snapshots require BOTH vector-step interval and new bank directory")
    if args.deferred_actor_every_vector_steps:
        if (args.baseline_mode != "canonical_continuous" or args.validation_every_episodes
                or args.eval_episodes or args.save_validation_snapshots or args.resume):
            parser.error("Deferred mode forbids training-time Val/Test/legacy snapshot and resume")
        if args.deferred_actor_dir.exists():
            parser.error("Deferred Actor bank must be new and empty")
    if args.horizon is not None:
        if args.episode_steps is not None and args.horizon != args.episode_steps:
            parser.error("Legacy --horizon disagrees with --episode-steps")
        args.episode_steps = args.horizon
    from scripts.gpu.v156_step_contract import resolve_episode_steps
    try:
        args.episode_steps = resolve_episode_steps(
            args.scenario, args.episode_steps, args.scenario_set)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    # The Warp's internal horizon is populated from the scenario YAML.
    # Never set an independent runtime override as V151 previously did.
    args.horizon = None
    minimum_steps = ((args.episodes+args.envs-1)//args.envs)*args.episode_steps
    if args.steps is None:args.steps=minimum_steps
    if args.steps < 1:parser.error("Invalid max vector steps")
    if args.baseline_mode != "canonical_continuous":
        parser.error("V151 XY-only experiment refuses hybrid: use V149 to run hybrid explicitly")
    if args.save_checkpoint is None:
        args.save_checkpoint = args.output.with_suffix(".model.pt")
    if args.validation_seed is None: args.validation_seed = args.seed + 100_000
    if args.eval_seed is None: args.eval_seed = args.seed + 200_000
    if args.validation_seed == args.eval_seed or args.validation_seed == args.seed or args.eval_seed == args.seed:
        parser.error("V147: training/validation/test seeds must be pairwise distinct")
    if any(s < 0 or s > 2**31 - 1 for s in (args.seed, args.validation_seed, args.eval_seed)):
        parser.error("V172: training/validation/test seeds must lie in int32 non-negative range [0, 2147483647]")
    if args.share_actor_parameters and (args.v147_inactive_agent_mask or args.v149_per_agent_alpha or args.resume is not None or args.checkpoint_interval or args.compile_networks):
        parser.error("V192 shared actor cannot combine with V147/V149, full-state resume/checkpoints or compile")
    if args.v149_per_agent_alpha:
        if args.algorithm != "masac" or args.baseline_mode != "canonical_continuous" or args.v147_inactive_agent_mask:
            parser.error("V149 alpha masking is opt-in MASAC/canonical only; cannot combine V147 variant")
    if args.v147_inactive_agent_mask and args.baseline_mode != "canonical_continuous":
        parser.error("V147 inactive-agent masking only applies to canonical_continuous")
    fast=bool(args.fast_t4_profile)
    if fast and args.v200_flex_baseline:
        from scripts.gpu.v200_flexible_config import validate_budget
        try:
            validate_budget(envs=args.envs,batch_size=args.batch_size,
                updates_per_step=args.updates_per_step,episodes=args.episodes,
                replay_capacity=args.replay_capacity,learning_starts=args.learning_starts,
                snapshot_stride=args.deferred_actor_every_vector_steps or 100)
        except ValueError as exc:parser.error(str(exc))
        if (args.replay_backend not in ('cuda_compact_fp16','cuda_compact_fp32')
            or args.world_device!='cuda:0'
            or args.learner_device not in ('cuda:0','cuda:1')
            or args.resume or args.checkpoint_interval
            or args.replay_action_mode!='raw' or args.baseline_mode!='canonical_continuous'
            or args.v147_inactive_agent_mask or args.v149_per_agent_alpha
            or args.fused_adam or args.amp_bf16 or args.amp_fp16
            or args.fp32_matmul_precision!='highest' or args.compile_networks):
            parser.error('V200 fast pilot requires compact CUDA replay, supported GPU routing, fresh run')
    elif fast:
        if (args.replay_capacity!=(524_288 if args.v197_single_gpu_compact else 1_024_000) or args.envs!=1024 or args.batch_size!=2048
            or args.replay_backend not in ('cuda_compact_fp16','cuda_compact_fp32') or args.learner_device not in ("cuda:0","cuda:1")
            or args.world_device!="cuda:0" or not 10000<=args.episodes<=12000
            or args.updates_per_step!=4 or args.resume or args.checkpoint_interval):
            parser.error("V196 fast T4x2 profile requires E1024/B2048/R1024000, 10-12k episodes, U4, GPU0+1, fresh actor-only training")
    elif args.v197_single_gpu_compact:
        parser.error("V197 one-GPU compact replay requires --fast-t4-profile")
    elif args.replay_capacity != 500_000:
        parser.error("V145 requires exactly 500,000 CPU replay transitions")
    if args.v197_single_gpu_compact and args.learner_device!="cuda:0":
        parser.error("V197 one-GPU compact profile must use learner cuda:0")
    if args.independent_bmm and (not fast or not args.batched_critics or args.share_actor_parameters
                                  or args.baseline_mode!='canonical_continuous'
                                  or args.v147_inactive_agent_mask or args.v149_per_agent_alpha):
        parser.error('Independent BMM requires fast canonical baseline + batched critics + six separate actors')
    if args.independent_bmm and args.amp_fp16:
        parser.error('Independent BMM supports FP32, TF32 and BF16, but not FP16 GradScaler')
    if args.amp_fp16 and args.amp_bf16:
        parser.error("Select only one of FP16 or BF16 AMP")
    if args.amp_bf16 and not (fast and args.batched_critics and (args.share_actor_parameters or args.independent_bmm)):
        parser.error("V197 BF16 AMP requires fast profile + shared actor + batched critics")
    if args.amp_fp16 and not (fast and args.batched_critics and args.share_actor_parameters):
        parser.error("V196 AMP requires fast profile + shared actor + batched critics")
    if args.batched_critics and not (fast and (args.share_actor_parameters or args.independent_bmm)):
        parser.error("Batched critics require V196 fast profile and shared actor")
    if not fast and (args.replay_backend in ('cuda_compact_fp16','cuda_compact_fp32') or args.fused_adam):
        parser.error("V196 GPU compact replay and fused Adam require --fast-t4-profile")
    if args.replay_backend=="disk_mmap":
        if args.replay_mmap_dir is None or args.resume or args.checkpoint_interval:
            parser.error("disk_mmap replay requires --replay-mmap-dir and forbids full-state resume/checkpoint")
        if args.replay_mmap_dir.exists():
            parser.error("disk_mmap backing directory already exists (must be fresh)")
        if not args.replay_mmap_dir.parent.is_dir():
            parser.error("disk_mmap parent directory is missing")
    elif args.replay_mmap_dir is not None:
        parser.error("--replay-mmap-dir requires --replay-backend disk_mmap")
    if not args.compact_replay:
        parser.error("V141 requires exact FP32 derived-state replay")
    if min(args.checkpoint_interval, args.eval_interval, args.uniform_warmup_transitions) < 0:
        parser.error("P02 intervals and uniform warmup transitions must be non-negative")
    if args.checkpoint_interval and args.save_checkpoint is None:
        parser.error("P02 periodic checkpointing requires --save-checkpoint for model and full state")
    if args.resume and not args.checkpoint_interval:
        parser.error("P02 resume requires --checkpoint-interval to continue saving full state")
    if args.save_validation_snapshots and not args.validation_every_episodes:
        parser.error("--save-validation-snapshots requires --validation-every-episodes > 0")
    if args.validation_every_episodes:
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

def build_initial_result(args):
    scenario_sha = __import__("hashlib").sha256(args.scenario.read_bytes()).hexdigest()
    scenario_lineage = {
        "3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5": "V103",
        "8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530": "V157",
    }.get(scenario_sha, "UNVERIFIED_SCENARIO")
    result = {
        "status": "RUNNING", "version": scenario_lineage, "scenario_lineage": scenario_lineage, "envs": args.envs, "steps": args.steps,
        "train_episode_target":int(args.episodes),"episode_step_limit":int(args.episode_steps),
        "validation_every_episodes":int(args.validation_every_episodes),"snapshot_keep_last":int(args.keep_model_snapshots),
        "algorithm": args.algorithm, "batch_size": args.batch_size,
        "seed":int(args.seed),"scenario_path":str(args.scenario),
        "scenario_sha256":scenario_sha,
        "learner_config": str(args.learner_config),
        "learning_starts": int(args.learning_starts), "log_interval": args.log_interval,
        "replay_capacity_requested": int(args.replay_capacity),
        "replay_action_mode": args.replay_action_mode,
        "baseline_mode": args.baseline_mode,
        "v199_independent_bmm": bool(getattr(args,"independent_bmm",False)),
        "fp32_matmul_precision": str(getattr(args,"fp32_matmul_precision","highest")),
        "v147_inactive_agent_mask": bool(args.v147_inactive_agent_mask),
        "v149_per_agent_alpha": bool(args.v149_per_agent_alpha),
        "comm_policy": ("event_driven_zero_oracle" if args.baseline_mode == "canonical_continuous" else "learned_compact_3"),
        "shield_penalty_lambda": float(args.shield_penalty_lambda),
        "dual_penalty_transitions_added": 0,
        "world_device": args.world_device, "learner_device": args.learner_device,
        "feasible_66cand_shield": True, "l2_corner_braking_fix": True,
        "strict_braking_terminate": bool(args.strict_braking_terminate),
        "updates": 0, "world_steps": 0, "episodes_ended_total": 0,
        "p02_operational_mode": {
            "eval_interval":int(args.eval_interval),
            "checkpoint_interval":int(args.checkpoint_interval),
            "validation_seed":int(args.validation_seed),
            "validation_episodes":int(args.validation_episodes),
            "uniform_warmup_transitions":int(args.uniform_warmup_transitions),
            "resume_requested":bool(args.resume),
            "save_validation_snapshots":bool(args.save_validation_snapshots),
            "validation_every_training_episodes":int(args.validation_every_episodes),
            "episode_steps":int(args.episode_steps),
            "training_target_episodes":int(args.episodes),
        },
        "deferred_actor_snapshot_every_vector_steps":int(args.deferred_actor_every_vector_steps),
        "deferred_actor_dir":str(args.deferred_actor_dir) if args.deferred_actor_dir else None,
        "validation_history":[],
        "uniform_random_exploration_rows":0,
        "periodic_model_checkpoint":None,
        "periodic_state_checkpoint":None,
        "best_validation_checkpoint":None,
        "termination_reason_counts": {
            "safety_failed": 0, "all_uavs_depleted": 0,
            "all_targets_confirmed_at_gcs": 0, "horizon_truncated": 0,
        },
        "safety_failure_type_counts": {
            "boundary_collision": 0, "building_collision": 0,
            "uav_pair_collision": 0, "braking_margin_warning": 0,
            "invalid_action": 0, "pair_2step_lookahead": 0,
        },
    }
    return result
