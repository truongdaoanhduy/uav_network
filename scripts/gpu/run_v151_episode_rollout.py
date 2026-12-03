#!/usr/bin/env python3
"""Frozen V157 Warp train runner plus opt-in V190 telemetry and V192 shared actors."""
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
from scripts.gpu.v168_overflow_guard import require_no_warp_overflow
from scripts.gpu import v176_actor_bank as deferred, v209_hparam_override as hp_overrides, v211_observation_preprocess as obs_pre
def _store_transitions(*args, **kwargs):
    from replay_v84 import store_transitions
    return store_transitions(*args,**kwargs)
def main() -> int:
    from scripts.gpu.v155_cli.v151 import parse_and_validate_args, build_initial_result
    args = parse_and_validate_args(ROOT, __doc__)
    result = build_initial_result(args)
    gpu_totals = None
    start = time.time()
    forensic = None
    reward_journal = None
    episode_journal = None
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
        torch.set_float32_matmul_precision(args.fp32_matmul_precision)
        import warp as wp; wp.init()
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
        hp = hp_overrides.apply_config(cfg,args,configure_learner(cfg,args),result)
        result.update(provenance(ROOT, cfg, args.scenario, args.learner_config, args.seed))
        result["learner_hyperparameters"] = asdict(hp)
        # Seed all three host-side PRNG families; CUDA RNG is seeded by PyTorch.  This is necessary for full-state parity across independently launched processes.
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
        from scripts.gpu import v196_profile_setup as profile
        from v140_training_recipe import (compile_network_forwards,
            flashsac_cosine_lr, set_optimizer_lr)
        expected_obs_dim = 514 + (35 if params.obs_schema_v2 else 0) + 1 + 3
        result["v140_replay_budget"]=profile.replay_budget(args,hp.replay_capacity,expected_obs_dim)
        # V167 N004 + V172 F2: bind Warp init/reset and world.guard() to active Torch CUDA stream.
        def _guard_world(w_obj, dev_str):
            s = wp.stream_from_torch(torch.cuda.current_stream(torch.device(dev_str))) if str(dev_str).startswith("cuda") and torch.cuda.is_available() else None
            if s is None:
                return w_obj.guard()
            with wp.ScopedStream(s):
                return w_obj.guard()
        stream = wp.stream_from_torch(torch.cuda.current_stream(torch.device(args.world_device))) if str(args.world_device).startswith("cuda") and torch.cuda.is_available() else None
        if stream is None:
            world = WarpParallelMissionV80(params)
        else:
            with wp.ScopedStream(stream):
                world = WarpParallelMissionV80(params)
        result["initial_world_invariants"] = _guard_world(world, args.world_device)
        obs_dim = int(world.buffers["obs"].shape[-1]) + 1 + int(world.buffers["mask"].shape[-1])
        state_dim = 6 * obs_dim
        if args.baseline_mode == "canonical_continuous":
            from uav_network.algorithms.baselines.canonical_continuous import (
                CanonicalContinuousMASAC, CanonicalContinuousMATD3,
            )
            if args.share_actor_parameters:
                learner_cls=profile.select_shared_actor(args)
            elif args.v149_per_agent_alpha:
                from uav_network.algorithms.baselines.v149_masked_continuous import CanonicalContinuousMASAC as MaskedMASACV149
                learner_cls = MaskedMASACV149
            elif args.v147_inactive_agent_mask:
                from uav_network.algorithms.baselines.v147_masked_continuous import (
                    CanonicalContinuousMASAC as MaskedMASAC, CanonicalContinuousMATD3 as MaskedMATD3)
                learner_cls = MaskedMATD3 if args.algorithm == "matd3" else MaskedMASAC
            else:
                learner_cls = profile.select_canonical_independent(args)
        else:
            learner_cls = MATD3 if args.algorithm == "matd3" else MASAC
        if args.resume is None:
            learner = learner_cls(
                cfg, observation_dim=obs_dim, state_dim=state_dim, device=args.learner_device,
            )
        else:
            # apply_full_state() constructs and restores the sole learner below.  Avoid allocating an unused optimizer/actor/critic on CUDA first.
            learner = None
        hp_overrides.apply_learner(learner,args,hp,result)
        if expected_obs_dim != obs_dim:raise RuntimeError("Wrong observed dimension")
        replay,profile_info=profile.create_replay(args,hp.replay_capacity,obs_dim,state_dim,learner)
        result.update(profile_info)
        result["v183_replay_backend"]=args.replay_backend
        result["v141_replay_capacity"]=replay.capacity
        result["replay_allocated_bytes"] = replay.allocated_bytes
        from zhang_xue.learners.actor_adapter import encode_actor_input_torch
        def encoded_obs():
            raw = wp.to_torch(world.buffers["obs"]).to(args.learner_device)
            masks = wp.to_torch(world.buffers["mask"]).to(args.learner_device, dtype=torch.float32)
            return obs_pre.transform(encode_actor_input_torch(raw,masks),args.v211_observation_transform)
        min_update_size = max(args.batch_size, int(args.learning_starts))
        from episode_metrics_v87 import CompletedEpisodeTracker, evaluate_policy_heldout
        ep_tracker = CompletedEpisodeTracker(args.envs, e_max_j=float(params.e_max_j), num_targets=int(params.num_targets),include_local_ds=bool(args.deferred_actor_every_vector_steps))
        from scripts.gpu.v190_episode_observability import start_for_training
        episode_journal=start_for_training(args,result)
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
            model_path=((ROOT/profile.source_for_shared_actor(args)) if args.share_actor_parameters else
                        (ROOT/"uav_network/algorithms/baselines"/(
                         "v149_masked_continuous.py" if args.v149_per_agent_alpha else
                         "v147_masked_continuous.py" if args.v147_inactive_agent_mask else "canonical_continuous.py"))
                        if args.baseline_mode=="canonical_continuous" else None),
            device_name=(torch.cuda.get_device_name(0) if args.learner_device.startswith("cuda") or args.learner_device=="cuda" else str(args.learner_device)),
        )
        identity.update(v192_shared_actor=bool(args.share_actor_parameters),
                        v196_batched_critics=bool(getattr(args,"batched_critics",False)),
                        v149_per_agent_alpha=bool(args.v149_per_agent_alpha),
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
            _guard_world(world, args.world_device)  # fail closed on malformed restored Warp environment
        result["v140_compiled_forward_count"]=(compile_network_forwards(learner,args.compile_mode) if args.compile_networks else 0)
        actor_bank=deferred.begin_run(args,obs_pre.bind_learner(learner,args,result),result)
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
            # V160: make PyTorch actor output and Warp environment use one CUDA stream.  Do not synchronize the entire device (which would serialize other training).
            _wp_stream = wp.stream_from_torch(torch.cuda.current_stream(act_cont.device)) if act_cont.is_cuda else None
            if _wp_stream is not None:
                with wp.ScopedStream(_wp_stream):
                    world.step(wp.from_torch(act_cont, dtype=wp.float32), wp.from_torch(act_dest, dtype=wp.int32))
            else:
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
            if episode_journal is not None:episode_journal.capture(ep_tracker,vector_step=i+1,policy_version=result["updates"])
            completed_training_episodes=len(ep_tracker.records["return"])
            goal_reached=(completed_training_episodes >= args.episodes)
            result["training_episodes_completed"]=completed_training_episodes
            result["train_episode_overshoot"]=max(0,completed_training_episodes-args.episodes)
            if _wp_stream is not None:
                with wp.ScopedStream(_wp_stream):
                    world.auto_reset_gpu()
            else:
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
                        # V161 opt-in: expose raw post-backward grad L2 norms  without touching the canonical learner or its optimizer.
                        from scripts.gpu.v198_amp_aware_forensics import gradient_metrics_amp_aware
                        metrics.update(gradient_metrics_amp_aware(
                            learner, actor_updated=("actor_loss" in metrics)))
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
                new_battery=ep_tracker.records["battery_pct"][previous_episode_record_count:]; previous_episode_record_count=completed_training_episodes
                step_result = {
                    "training_episodes_completed": completed_training_episodes,
                    "train_episode_target":int(args.episodes),
                    "episode_step_limit":int(args.episode_steps),
                    "train_episode_return_mean":sum(new_returns)/len(new_returns) if new_returns else None,
                    "train_episode_length_mean":sum(new_lengths)/len(new_lengths) if new_lengths else None,
                    "train_episode_delivery_pct_mean":sum(new_deliveries)/len(new_deliveries) if new_deliveries else None,
                    "train_episode_coverage_pct_mean":sum(new_coverage)/len(new_coverage) if new_coverage else None, "train_episode_battery_pct_mean":sum(new_battery)/len(new_battery) if new_battery else None,
                    "vector_step": i + 1, "true_transition_count": (i + 1) * args.envs,
                    "counts_scope": "since_previous_progress_record",
                    "window_start_vector_step": window_start,
                    "cumulative_episode_count": cumulative[0],
                    "training_reward_mean": float(stored["training_reward"].mean().item()),
                    "shield_cost_mean": float(stored["shield_cost"].mean().item()),
                    "mean_reward": float(rew.mean().item()), "episodes_ended": sv[0],
                    "termination_reason_counts": step_tr, "safety_failure_type_counts": step_sr,
                }
                if args.deferred_actor_every_vector_steps: step_result.update(deferred.completed_episode_metrics(ep_tracker,completed_training_episodes,len(new_returns)))
                if step_updates:
                    step_result["updates"] = step_updates
                    if args.lr_schedule=="flashsac_cosine":
                        step_result["learning_rate"]=result["v140_last_learning_rate"]
                last_record = step_result
                with args.output.with_suffix(".progress.jsonl").open("a") as progress:
                    progress.write(json.dumps(step_result, allow_nan=False) + "\n")
            # Validation uses a distinct fixed seed from the final held-out test.  Its RNG effects are isolated from the training actor/replay sampler.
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
            if actor_bank: actor_bank.capture(learner,i+1,episodes=completed_training_episodes,final=goal_reached)
            if goal_reached:
                break
        if len(ep_tracker.records["return"]) < args.episodes:
            raise RuntimeError("Training episode goal unmet by max vector steps: "+
                str(len(ep_tracker.records["return"]))+"/"+str(args.episodes))
        deferred.verify_run(actor_bank,result)
        result["actual_training_vector_steps"]=int(result["world_steps"])
        result["actual_training_world_transitions"]=int(result["world_steps"])*int(args.envs)
        result["completed_episodes_at_target"]=len(ep_tracker.records["return"])
        sync_totals()
        result["final_world_invariants"] = _guard_world(world, args.world_device)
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
        # V167 N006: release training Warp world VRAM before allocating 1000-env final held-out world.
        del world
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        snap_dir=args.save_checkpoint.parent/(args.save_checkpoint.stem+".eval_snapshots")
        result["retained_validation_snapshots"]=[str(p) for p in sorted(snap_dir.glob("step*.pt"))]
        result["completed_episodes_summary"] = ep_tracker.summary()
        if args.save_checkpoint is not None:
            args.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            learner.save(args.save_checkpoint)
            result["saved_checkpoint"] = str(args.save_checkpoint)
        if args.eval_episodes > 0:
            # BenchMARL-like selection protocol: freeze the best VALIDATION snapshot,  test it ONCE on heldout seeds. Final/last policy stored separately.
            if best_checkpoint is not None:
                del learner
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                selected=learner_cls.load(best_checkpoint,device=args.learner_device)
            else:
                selected=learner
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
        if episode_journal is not None:episode_journal.close()
        if forensic is not None:forensic.close()
        if reward_journal is not None:reward_journal.close()
        result["elapsed_s"] = round(time.time() - start, 3)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "V84_ROLLOUT_COMPLETED" else (3 if result["status"].startswith("BLOCKED") else 1)
if __name__ == "__main__":
    sys.exit(main())
