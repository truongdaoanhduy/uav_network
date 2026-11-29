#!/usr/bin/env python3
"""V84 verified GPU-vectorized Warp worlds -> MATD3/MASAC rollout with shield-aware replay.
Extends V82 without breaking V80/V82 contracts:
- Adds `--replay-action-mode {raw,executed,dual}` and `--shield-penalty-lambda` as experimental learning-tuple variants.
  Raw replay is a valid shielded-environment formulation; variants require ablations.
- Accumulates episode/termination/safety counters on-device and syncs only on `--log-interval`
  or final step (Issue #24), while retaining every-step `require_no_warp_overflow` before
  `world.auto_reset_gpu()` and fail-closed physical commit.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
import traceback
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/zhang_xue/src")]
def require_no_warp_overflow(world, vector_step: int) -> None:
    """Fail closed on any MAC event overflow before the earliest auto reset."""
    import warp as wp
    count = int(wp.to_torch(world.network.data["overflow"]).sum().item())
    if count:
        raise RuntimeError(
            f"Warp packet event/gen overflow at vector_step={vector_step}: "
            f"{count} events before selective auto-reset"
        )
def _store_transitions(replay, old, state, action, rew, nextobs, nextstate, term,
                       world, params, learner_device, mode, lam, *, return_details=False):
    from replay_v84 import store_transitions
    return store_transitions(replay, old, state, action, rew, nextobs, nextstate, term,
                             world, params, learner_device, mode, lam,
                             return_details=return_details)
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["matd3", "masac"], required=True)
    parser.add_argument("--scenario", type=Path, default=ROOT / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml")
    parser.add_argument("--learner-config", type=Path, default=ROOT / "configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml")
    parser.add_argument("--scenario-set", action="append", default=[])
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=None, help="Optional MAX vector steps; auto-derived from completed episode budget")
    parser.add_argument("--episodes", type=int, default=20000, help="TARGET actual completed training episodes (not vector steps)")
    parser.add_argument("--episode-steps", type=int, default=1000, help="Max simulator steps PER episode; V103=900 is overridden only at runtime")
    parser.add_argument("--validation-every-episodes", type=int, default=1000, help="Run held-out validation after each N completed TRAINING episodes")
    parser.add_argument("--keep-model-snapshots", type=int, default=3, help="BenchMARL-like retention; independent best/latest/final files")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=None, help="Legacy alias; must agree with --episode-steps")
    parser.add_argument("--strict-braking-terminate", action="store_true")
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-starts", type=int, default=131072)
    parser.add_argument("--replay-capacity", type=int, default=500_000)
    parser.add_argument("--replay-device", choices=["cpu"], default="cpu", help="V141 replay CPU-only")
    parser.add_argument("--compact-replay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-networks", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--compile-mode", choices=["default","reduce-overhead","max-autotune"], default="default")
    parser.add_argument("--lr-schedule", choices=["constant","flashsac_cosine"], default="flashsac_cosine")
    parser.add_argument("--lr-peak", type=float, default=0.0003)
    parser.add_argument("--lr-end", type=float, default=0.00015)
    parser.add_argument("--replay-action-mode", choices=["raw", "raw_penalized", "executed", "dual"], default="raw")
    parser.add_argument("--baseline-mode", choices=["hybrid", "canonical_continuous"], default="canonical_continuous")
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
    if args.episodes < 1 or args.episode_steps < 1 or args.envs < 1 or args.log_interval < 1:
        parser.error("Episodes, episode-steps, envs and log-interval must be positive")
    if args.validation_every_episodes < 0 or args.keep_model_snapshots < 1:
        parser.error("Invalid validation cadence or snapshot retention")
    if args.eval_interval:
        parser.error("V151 uses --validation-every-episodes (actual completed episodes), not --eval-interval")
    if args.horizon is not None and args.horizon != args.episode_steps:
        parser.error("--horizon must equal --episode-steps in V151")
    args.horizon = args.episode_steps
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
    if args.save_validation_snapshots and not args.validation_every_episodes:
        parser.error("--save-validation-snapshots requires --eval-interval > 0")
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
    result = {
        "status": "RUNNING", "version": "V151", "scenario_lineage": "V103", "envs": args.envs, "steps": args.steps,
        "train_episode_target":int(args.episodes),"episode_step_limit":int(args.episode_steps),
        "validation_every_episodes":int(args.validation_every_episodes),"snapshot_keep_last":int(args.keep_model_snapshots),
        "algorithm": args.algorithm, "batch_size": args.batch_size,
        "seed":int(args.seed),"scenario_path":str(args.scenario),
        "scenario_sha256":__import__("hashlib").sha256(args.scenario.read_bytes()).hexdigest(),
        "learner_config": str(args.learner_config),
        "learning_starts": int(args.learning_starts), "log_interval": args.log_interval,
        "replay_capacity_requested": int(args.replay_capacity),
        "replay_action_mode": args.replay_action_mode,
        "baseline_mode": args.baseline_mode,
        "v147_inactive_agent_mask": bool(args.v147_inactive_agent_mask),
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
    gpu_totals = None
    start = time.time()
    forensic = None
    reward_journal = None
    if args.forensic_reward_log:
        from v138_forensic_journal import StepRewardJournal
        reward_journal = StepRewardJournal(args.output.with_suffix(".reward.jsonl"))
    if args.forensic_optimizer_log:
        from v138_forensic_journal import ForensicJournal
        forensic = ForensicJournal(args.output.with_suffix(".optimizer.jsonl"))
    try:
        if not args.allow_experimental_physics:
            result["status"] = "BLOCKED_EXPERIMENTAL_PHYSICS_REQUIRES_ACK"
            raise RuntimeError("add --allow-experimental-physics after reviewing V83 scope")
        import torch
        import warp as wp
        from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
        from uav_network.algorithms.configuration.loader import load_learner_config
        from uav_network.algorithms.matd3.learner import MATD3
        from uav_network.algorithms.masac.learner import MASAC
        from uav_network.algorithms.core.replay import TensorReplayBuffer
        from p02_run_state import (
            run_identity,read_full_state,apply_full_state,save_full_state,
            save_model_atomic,validation_rank,uniform_warmup_action,isolated_rng,
        )
        for dev in (args.world_device, args.learner_device):
            if dev == "cuda" or dev.startswith("cuda:"):
                idx = 0 if dev == "cuda" else int(dev.split(":")[1])
                if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
                    raise RuntimeError(f"CUDA unavailable: {dev}")
                torch.cuda.set_device(idx)
                torch.cuda.reset_peak_memory_stats(idx)
        cfg = load_learner_config(args.learner_config)
        from rollout_v82_contracts import configure_learner, provenance, mission_snapshot
        hp = configure_learner(cfg, args)
        result.update(provenance(ROOT, cfg, args.scenario, args.learner_config, args.seed))
        result["learner_hyperparameters"] = asdict(hp)
        # Seed all three host-side PRNG families; CUDA RNG is seeded by PyTorch.
        # This is necessary for full-state parity across independently launched processes.
        import random
        import numpy as np
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        overrides = {"strict_braking_terminate": bool(args.strict_braking_terminate)}
        if args.horizon is not None:
            overrides["horizon"] = int(args.horizon)
        params = GPUWorldV80Params.from_yaml(
            args.scenario, envs=args.envs, device=args.world_device, seed=args.seed,
            scenario_overrides=tuple(args.scenario_set), **overrides,
        )
        result["world_params"] = asdict(params)
        from v141_cpu_only_replay import CPUOnlyReplay
        from v140_training_recipe import (replay_preflight,
            compile_network_forwards, flashsac_cosine_lr, set_optimizer_lr)
        expected_obs_dim = 514 + (35 if params.obs_schema_v2 else 0) + 1 + 3
        result["v140_replay_budget"] = replay_preflight(capacity=hp.replay_capacity,
            obs_dim=expected_obs_dim,device=args.replay_device,compact=args.compact_replay)
        world = WarpParallelMissionV80(params)
        result["initial_world_invariants"] = world.guard()
        obs_dim = int(world.buffers["obs"].shape[-1]) + 1 + int(world.buffers["mask"].shape[-1])
        state_dim = 6 * obs_dim
        if args.baseline_mode == "canonical_continuous":
            from uav_network.algorithms.baselines.canonical_continuous import (
                CanonicalContinuousMASAC, CanonicalContinuousMATD3,
            )
            if args.v149_per_agent_alpha:
                from uav_network.algorithms.baselines.v149_masked_continuous import CanonicalContinuousMASAC as MaskedMASACV149
                learner_cls = MaskedMASACV149
            elif args.v147_inactive_agent_mask:
                from uav_network.algorithms.baselines.v147_masked_continuous import (
                    CanonicalContinuousMASAC as MaskedMASAC, CanonicalContinuousMATD3 as MaskedMATD3)
                learner_cls = MaskedMATD3 if args.algorithm == "matd3" else MaskedMASAC
            else:
                learner_cls = CanonicalContinuousMATD3 if args.algorithm == "matd3" else CanonicalContinuousMASAC
        else:
            learner_cls = MATD3 if args.algorithm == "matd3" else MASAC
        if args.resume is None:
            learner = learner_cls(
                cfg, observation_dim=obs_dim, state_dim=state_dim, device=args.learner_device,
            )
        else:
            # apply_full_state() constructs and restores the sole learner below.
            # Avoid allocating an unused optimizer/actor/critic on CUDA first.
            learner = None
        if expected_obs_dim != obs_dim:raise RuntimeError("Wrong observed dimension")
        replay_cls = CPUOnlyReplay
        replay = replay_cls(
            hp.replay_capacity, (6, obs_dim), state_dim,
            device="cpu", continuous_dim=2, seed=args.seed,
        )
        if replay.capacity != 500_000 or any(v.device.type!="cpu" for v in replay.data.values()):
            raise RuntimeError("V141 CPU-only replay storage invariant failed")
        result["v141_replay_location"]="cpu"
        result["v141_replay_capacity"]=replay.capacity
        result["replay_allocated_bytes"] = replay.allocated_bytes
        from zhang_xue.learners.actor_adapter import encode_actor_input_torch
        def encoded_obs():
            raw = wp.to_torch(world.buffers["obs"]).to(args.learner_device)
            masks = wp.to_torch(world.buffers["mask"]).to(args.learner_device, dtype=torch.float32)
            return encode_actor_input_torch(raw, masks)
        min_update_size = max(args.batch_size, int(args.learning_starts))
        from episode_metrics_v87 import CompletedEpisodeTracker, evaluate_policy_heldout
        ep_tracker = CompletedEpisodeTracker(args.envs, e_max_j=float(params.e_max_j), num_targets=15)
        gpu_totals = torch.zeros(11, dtype=torch.int64, device=args.learner_device)
        last_record = None
        previous_logged_totals = [0] * 11
        previous_logged_step = 0
        best_rank = None
        best_checkpoint = None
        start_step = 0
        identity=run_identity(
            args, runner_path=Path(__file__), scenario_path=args.scenario,
            learner_path=args.learner_config,
            model_path=(ROOT/"uav_network/algorithms/baselines/"/
                        ("v149_masked_continuous.py" if args.v149_per_agent_alpha else
                         "v147_masked_continuous.py" if args.v147_inactive_agent_mask else "canonical_continuous.py")
                        if args.baseline_mode=="canonical_continuous" else None),
            device_name=(torch.cuda.get_device_name(0) if args.learner_device.startswith("cuda") or args.learner_device=="cuda" else str(args.learner_device)),
        )
        identity.update(v149_per_agent_alpha=bool(args.v149_per_agent_alpha),
            v151_train_episodes=int(args.episodes),v151_episode_steps=int(args.episode_steps),
            v151_validation_every_episodes=int(args.validation_every_episodes),
            v151_keep_model_snapshots=int(args.keep_model_snapshots))
        identity.update(v140_replay_device=args.replay_device,
            v140_compact_replay=bool(args.compact_replay),
            v140_compile=bool(args.compile_networks), v140_compile_mode=args.compile_mode,
            v140_lr_schedule=args.lr_schedule,v140_lr_peak=args.lr_peak,
            v140_lr_end=args.lr_end,v140_lr_total_steps=int(args.steps))
        if args.resume is not None:
            bundle=read_full_state(args.resume,identity)
            start_step=int(bundle["vector_step"])
            if start_step>=args.steps:
                raise ValueError("P02 target total --steps must be greater than resume checkpoint step")
            learner=apply_full_state(
                bundle,learner_cls=learner_cls,device=args.learner_device,
                world=world,replay=replay,tracker=ep_tracker,gpu_totals=gpu_totals,
            )
            result=dict(bundle["result"])
            result["steps"] = args.steps
            result["p02_operational_mode"] = dict(result["p02_operational_mode"])
            result["p02_operational_mode"]["resume_requested"] = True
            result["status"]="RUNNING"
            result["resume_from"]=str(args.resume)
            result["resume_from_vector_step"]=start_step
            result["target_total_steps"]=args.steps
            result["integration_pass"]=False
            result["validation_history"]=list(result.get("validation_history",[]))
            previous_logged_totals=list(bundle["previous_logged_totals"])
            previous_logged_step=int(bundle["previous_logged_step"])
            last_record=bundle["last_record"]
            best_rank=tuple(bundle["best_rank"]) if bundle["best_rank"] is not None else None
            best_checkpoint=Path(bundle["best_checkpoint"]) if bundle["best_checkpoint"] else None
            if best_checkpoint is not None and not best_checkpoint.is_file():
                raise ValueError("P02 resume missing previous best validation checkpoint: "+str(best_checkpoint))
            world.guard()  # fail closed on malformed restored Warp environment
        if args.compile_networks:
            result["v140_compiled_forward_count"]=compile_network_forwards(learner,args.compile_mode)
        else:result["v140_compiled_forward_count"]=0
        result["v140_lr_schedule"]=args.lr_schedule
        result["v140_training_recipe"]=dict(envs=args.envs,batch_size=args.batch_size,
            replay_capacity=args.replay_capacity,replay_device=args.replay_device,
            compile_networks=bool(args.compile_networks),compile_mode=args.compile_mode,
            lr_peak=args.lr_peak,lr_end=args.lr_end,learning_starts=args.learning_starts)
        # Approximate maximum SGD budget for cosine schedule; updates are counted exactly in logs.
        next_validation_episode=((len(ep_tracker.records["return"])//max(1,args.validation_every_episodes))+1)*max(1,args.validation_every_episodes)
        last_validated_episode=0 if not result.get("validation_history") else int(result["validation_history"][-1].get("training_episodes_completed",0))
        previous_episode_record_count=len(ep_tracker.records["return"])
        warmup_vector_steps=(max(args.batch_size,args.learning_starts)+args.envs-1)//args.envs
        max_update_count=max(1,(args.steps-warmup_vector_steps+1)*args.updates_per_step)
        def sync_totals():
            if gpu_totals is None:
                return
            tot = gpu_totals.cpu().tolist()
            result["episodes_ended_total"] = tot[0]
            result["termination_reason_counts"] = dict(zip(
                ("safety_failed", "all_uavs_depleted", "all_targets_confirmed_at_gcs", "horizon_truncated"), tot[1:5]))
            result["safety_failure_type_counts"] = dict(zip(
                ("boundary_collision", "building_collision", "uav_pair_collision",
                 "braking_margin_warning", "invalid_action", "pair_2step_lookahead"), tot[5:11]))
            result["counts_complete_for_recorded_world_steps"] = True
        for i in range(start_step,args.steps):
            old = encoded_obs()
            state = old.reshape(args.envs, -1)
            if i*args.envs < args.uniform_warmup_transitions:
                action=uniform_warmup_action(old)
                result["uniform_random_exploration_rows"] += args.envs
            else:
                action = learner.act_batch(old, deterministic=False, return_tensors=True)
            act_cont = action.continuous.to(args.world_device).contiguous()
            act_dest = action.destination.to(device=args.world_device, dtype=torch.int32).contiguous()
            world.step(wp.from_torch(act_cont, dtype=wp.float32), wp.from_torch(act_dest, dtype=wp.int32))
            nextobs = encoded_obs()
            nextstate = nextobs.reshape(args.envs, -1)
            rew = wp.to_torch(world.buffers["reward"]).to(args.learner_device, dtype=torch.float32).clone()
            term = wp.to_torch(world.buffers["terminated"]).to(args.learner_device, dtype=torch.float32).clone()
            trunc = wp.to_torch(world.buffers["truncated"]).to(args.learner_device, dtype=torch.float32).clone()
            t_reason = wp.to_torch(world.buffers["termination_reason"]).to(args.learner_device).clone()
            s_reason = wp.to_torch(world.buffers["safety_reason"]).to(args.learner_device).clone()
            require_no_warp_overflow(world, i + 1)
            result["overflow_checked_steps"] = i + 1
            stored = _store_transitions(
                replay, old, state, action, rew, nextobs, nextstate, term,
                world, params, args.learner_device,
                args.replay_action_mode, float(args.shield_penalty_lambda), return_details=True,
            )
            result["dual_penalty_transitions_added"] += stored["extra_rows"]
            result["true_transition_count"] = (i + 1) * args.envs
            result["replay_rows_inserted"] = result.get("replay_rows_inserted", 0) + args.envs + stored["extra_rows"]
            ep_tracker.record_step_world(world, rew, (term + trunc).clamp(max=1.0), t_reason)
            completed_training_episodes=len(ep_tracker.records["return"])
            goal_reached=(completed_training_episodes >= args.episodes)
            result["training_episodes_completed"]=completed_training_episodes
            result["train_episode_overshoot"]=max(0,completed_training_episodes-args.episodes)
            world.auto_reset_gpu()

            step_vec = torch.stack((
                (term + trunc).clamp(max=1.0).to(torch.int64).sum(),
                ((t_reason & 1) != 0).to(torch.int64).sum(),
                ((t_reason & 2) != 0).to(torch.int64).sum(),
                ((t_reason & 4) != 0).to(torch.int64).sum(),
                ((t_reason & 8) != 0).to(torch.int64).sum(),
                ((s_reason & 1) != 0).to(torch.int64).sum(),
                ((s_reason & 2) != 0).to(torch.int64).sum(),
                ((s_reason & 4) != 0).to(torch.int64).sum(),
                ((s_reason & 8) != 0).to(torch.int64).sum(),
                ((s_reason & 16) != 0).to(torch.int64).sum(),
                ((s_reason & 32) != 0).to(torch.int64).sum(),
            ))
            gpu_totals += step_vec
            if reward_journal is not None:reward_journal.capture(i + 1, args.envs, rew)
            should_log = ((i + 1) % args.log_interval == 0 or i + 1 == args.steps or goal_reached)
            step_updates = []
            result["world_steps"] = i + 1
            if result["true_transition_count"] >= min_update_size and len(replay) >= args.batch_size:
                for _ in range(args.updates_per_step):
                    if args.lr_schedule=="flashsac_cosine":
                        lr=flashsac_cosine_lr(result["updates"],max_update_count,
                            peak=args.lr_peak,end=args.lr_end,
                            warmup_steps=max(1,int(1e-6*max_update_count)),initial=args.lr_peak)
                        set_optimizer_lr(learner,lr)
                        result["v140_last_learning_rate"]=lr
                    metrics = {k: float(v) for k, v in learner.update(replay.sample(args.batch_size, target_device=args.learner_device)).items()}
                    if not all(math.isfinite(v) for v in metrics.values()):
                        raise FloatingPointError("non-finite learner metrics")
                    step_updates.append(metrics)
                    result["updates"] += 1
                    if forensic is not None:
                        forensic.capture(i + 1, args.envs, result["updates"], metrics)
            result["world_steps"] = i + 1
            if should_log:
                if forensic is not None:forensic.flush()
                if reward_journal is not None:reward_journal.flush()
                cumulative = gpu_totals.cpu().tolist()
                sv = [x - y for x, y in zip(cumulative, previous_logged_totals)]
                window_start = previous_logged_step + 1
                previous_logged_totals, previous_logged_step = cumulative, i + 1
                step_tr = {
                    "safety_failed": sv[1], "all_uavs_depleted": sv[2],
                    "all_targets_confirmed_at_gcs": sv[3], "horizon_truncated": sv[4],
                }
                step_sr = {
                    "boundary_collision": sv[5], "building_collision": sv[6],
                    "uav_pair_collision": sv[7], "braking_margin_warning": sv[8],
                    "invalid_action": sv[9], "pair_2step_lookahead": sv[10],
                }
                new_returns=ep_tracker.records["return"][previous_episode_record_count:]
                new_lengths=ep_tracker.records["length"][previous_episode_record_count:]
                new_deliveries=ep_tracker.records["gcs_delivery_pct"][previous_episode_record_count:]
                new_coverage=ep_tracker.records["team_coverage_pct"][previous_episode_record_count:]
                previous_episode_record_count=completed_training_episodes
                step_result = {
                    "training_episodes_completed": completed_training_episodes,
                    "train_episode_target":int(args.episodes),
                    "episode_step_limit":int(args.episode_steps),
                    "train_episode_return_mean":sum(new_returns)/len(new_returns) if new_returns else None,
                    "train_episode_length_mean":sum(new_lengths)/len(new_lengths) if new_lengths else None,
                    "train_episode_delivery_pct_mean":sum(new_deliveries)/len(new_deliveries) if new_deliveries else None,
                    "train_episode_coverage_pct_mean":sum(new_coverage)/len(new_coverage) if new_coverage else None,
                    "vector_step": i + 1, "true_transition_count": (i + 1) * args.envs,
                    "counts_scope": "since_previous_progress_record",
                    "window_start_vector_step": window_start,
                    "cumulative_episode_count": cumulative[0],
                    "training_reward_mean": float(stored["training_reward"].mean().item()),
                    "shield_cost_mean": float(stored["shield_cost"].mean().item()),
                    "mean_reward": float(rew.mean().item()), "episodes_ended": sv[0],
                    "termination_reason_counts": step_tr, "safety_failure_type_counts": step_sr,
                }
                if step_updates:
                    step_result["updates"] = step_updates
                    if args.lr_schedule=="flashsac_cosine":
                        step_result["learning_rate"]=result["v140_last_learning_rate"]
                last_record = step_result
                with args.output.with_suffix(".progress.jsonl").open("a") as progress:
                    progress.write(json.dumps(step_result, allow_nan=False) + "\n")
            # Validation uses a distinct fixed seed from the final held-out test.
            # Its RNG effects are isolated from the training actor/replay sampler.
            validation_due = bool(args.validation_every_episodes and
                (completed_training_episodes >= next_validation_episode or
                 (goal_reached and completed_training_episodes > last_validated_episode)))
            if validation_due:
                with isolated_rng():
                    validation=evaluate_policy_heldout(
                        learner,args.scenario,args.scenario_set,
                        episodes=args.validation_episodes,eval_seed=args.validation_seed,
                        horizon=int(params.horizon),world_device=args.world_device,
                        learner_device=args.learner_device,
                        strict_braking_terminate=bool(args.strict_braking_terminate),
                    )
                rank=validation_rank(validation)
                row={"training_episodes_completed":completed_training_episodes,
                     "episode_step_limit":int(args.episode_steps),
                     "validation_episodes_requested":int(args.validation_episodes),
                     "vector_step":i+1,
                     "true_transition_count":(i+1)*args.envs,
                     "world_seed":args.seed,"envs":args.envs,
                     "algorithm":args.algorithm,
                     "score_rank":list(rank),"evaluation":validation}
                if args.save_validation_snapshots:
                    import hashlib
                    snapshot_dir=args.save_checkpoint.parent/(args.save_checkpoint.stem+".eval_snapshots")
                    snapshot_dir.mkdir(parents=True,exist_ok=True)
                    snapshot_path=snapshot_dir/("step"+str(i+1).zfill(8)+".pt")
                    if snapshot_path.exists():
                        raise FileExistsError("refuse to overwrite immutable validation snapshot "+str(snapshot_path))
                    save_model_atomic(learner,snapshot_path)
                    sha=hashlib.sha256()
                    with snapshot_path.open("rb") as checkpoint_reader:
                        for chunk in iter(lambda:checkpoint_reader.read(2*1024*1024),b""):
                            sha.update(chunk)
                    row["model_snapshot_path"]=str(snapshot_path)
                    row["model_snapshot_sha256"]=sha.hexdigest()
                    row["model_snapshot_bytes"]=snapshot_path.stat().st_size
                    retained=sorted(snapshot_dir.glob("step*.pt"))
                    while len(retained)>args.keep_model_snapshots:
                        retained.pop(0).unlink()
                    row["model_snapshot_retention"]=int(args.keep_model_snapshots)
                    row["model_snapshot_retained_now"]=snapshot_path.is_file()
                result["validation_history"].append(row)
                with args.output.with_suffix(".validation.jsonl").open("a") as f:
                    f.write(json.dumps(row,allow_nan=False)+"\n")
                if best_rank is None or rank>best_rank:
                    best_rank=rank
                    best_checkpoint=args.save_checkpoint.with_name(args.save_checkpoint.stem+".best.pt")
                    save_model_atomic(learner,best_checkpoint)
                    result["best_validation_checkpoint"]=str(best_checkpoint)
                    result["best_validation_score_rank"]=list(best_rank)
                    result["best_validation_at_vector_step"]=i+1
                    result["best_validation_at_training_episode"]=completed_training_episodes
                last_validated_episode=completed_training_episodes
                next_validation_episode=((completed_training_episodes//args.validation_every_episodes)+1)*args.validation_every_episodes
            if args.checkpoint_interval and ((i+1)%args.checkpoint_interval==0 or i+1==args.steps):
                model_path=args.save_checkpoint.with_name(args.save_checkpoint.stem+".latest.pt")
                save_model_atomic(learner,model_path)
                result["periodic_model_checkpoint"]=str(model_path)
                result["periodic_state_checkpoint"]=str(args.state_checkpoint)
                result["last_full_state_saved_at_vector_step"]=i+1
                # Save every mutable subsystem plus Replay and CUDA RNG for full resume.
                info=save_full_state(
                    args.state_checkpoint,identity=identity,learner=learner,
                    world=world,replay=replay,tracker=ep_tracker,gpu_totals=gpu_totals,
                    vector_step=i+1,result=result,previous_totals=previous_logged_totals,
                    previous_step=previous_logged_step,last_record=last_record,
                    best_rank=best_rank,best_checkpoint=best_checkpoint,
                )
                result["last_full_state_size_bytes"]=info["size_bytes"]
            if goal_reached:
                break

        if len(ep_tracker.records["return"]) < args.episodes:
            raise RuntimeError("Training episode goal unmet by max vector steps: "+
                str(len(ep_tracker.records["return"]))+"/"+str(args.episodes))
        result["actual_training_vector_steps"]=int(result["world_steps"])
        result["actual_training_world_transitions"]=int(result["world_steps"])*int(args.envs)
        result["completed_episodes_at_target"]=len(ep_tracker.records["return"])
        sync_totals()
        result["final_world_invariants"] = world.guard()
        result["cuda_peak_memory_bytes"] = {
            dev: {
                "max_allocated": int(torch.cuda.max_memory_allocated(0 if dev == "cuda" else int(dev.split(":")[1]))),
                "max_reserved": int(torch.cuda.max_memory_reserved(0 if dev == "cuda" else int(dev.split(":")[1]))),
            }
            for dev in sorted(set((args.world_device, args.learner_device)))
            if dev == "cuda" or dev.startswith("cuda:")
        }
        if any(not torch.isfinite(p).all() for p in learner.parameters()):
            raise FloatingPointError("non-finite final model parameters")
        result["mission_snapshot"] = mission_snapshot(world)
        snap_dir=args.save_checkpoint.parent/(args.save_checkpoint.stem+".eval_snapshots")
        result["retained_validation_snapshots"]=[str(p) for p in sorted(snap_dir.glob("step*.pt"))]
        result["completed_episodes_summary"] = ep_tracker.summary()
        if args.save_checkpoint is not None:
            args.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            learner.save(args.save_checkpoint)
            result["saved_checkpoint"] = str(args.save_checkpoint)
        if args.eval_episodes > 0:
            # BenchMARL-like selection protocol: freeze the best VALIDATION snapshot,
            # test it ONCE on heldout seeds. Final/last policy stored separately.
            selected=learner
            if best_checkpoint is not None:
                selected=learner_cls.load(best_checkpoint,device=args.learner_device)
            result["heldout_test_model_selection"]="best_validation" if best_checkpoint else "final_no_validation"
            result["heldout_test_checkpoint"]=str(best_checkpoint) if best_checkpoint else result.get("saved_checkpoint")
            result["heldout_evaluation"] = evaluate_policy_heldout(
                selected, args.scenario, args.scenario_set,
                episodes=int(args.eval_episodes), eval_seed=int(args.eval_seed),
                horizon=int(params.horizon), world_device=args.world_device,
                learner_device=args.learner_device,
                strict_braking_terminate=bool(args.strict_braking_terminate),
            )
        result["integration_pass"] = True
        result["safety_gate_pass"] = result["termination_reason_counts"]["safety_failed"] == 0
        result["learning_updates_executed"] = result["updates"] > 0
        result["scientific_status"] = "CONVERGENCE_AND_MISSION_SUCCESS_UNPROVEN"
        result["replay_formulation"] = (
            "SHIELDED_ENVIRONMENT_MDP" if args.replay_action_mode == "raw" else
            "ADAPTION_PENALTY_OBJECTIVE" if args.replay_action_mode == "raw_penalized" else
            "EXPERIMENTAL_RELABELLED_SAFE_ACTION_TUPLES")
        result["safe_action_relabelling_idempotence_certified"] = False
        result["status"] = "V84_ROLLOUT_COMPLETED"
        result["final_record"] = last_record
    except Exception as exc:
        if result["status"] == "RUNNING":
            result["status"] = "FAIL"
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        if gpu_totals is not None and "sync_totals" in locals():
            try:
                sync_totals()
            except Exception as counter_error:
                result["counts_complete_for_recorded_world_steps"] = False
                result["counter_readback_error"] = str(counter_error)
    finally:
        if forensic is not None:forensic.close()
        if reward_journal is not None:reward_journal.close()
        result["elapsed_s"] = round(time.time() - start, 3)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "V84_ROLLOUT_COMPLETED" else (3 if result["status"].startswith("BLOCKED") else 1)


if __name__ == "__main__":
    sys.exit(main())
