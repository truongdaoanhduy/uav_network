#!/usr/bin/env python3
"""Additive V151 code generator: converts pinned V149 into episode-budgeted XY-only runner."""
from __future__ import annotations
from pathlib import Path
import argparse,ast,hashlib,json
def replace_once(source,needle,replacement):
    count=source.count(needle)
    if count!=1:raise ValueError(f"Expected exactly 1 anchor ({count}): {needle[:140]!r}")
    return source.replace(needle,replacement,1)
def build(repo:Path):
    repo=repo.resolve()
    v149=repo/"scripts/gpu/run_v149_audited_rollout.py"
    data=v149.read_text()
    original_sha=hashlib.sha256(data.encode()).hexdigest()
    s=data
    changes=[
      ('default=ROOT / "research/zhang_xue/configs/scenario_v77_nfz_multi_1km.yaml"','default=ROOT / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"'),
      ('default=ROOT / "configs/learners/v81_matd3_masac_stable.yaml"','default=ROOT / "configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml"'),
      ('parser.add_argument("--steps", type=int, default=900)','parser.add_argument("--steps", type=int, default=None, help="Optional MAX vector steps; auto-derived from completed episode budget")\n    parser.add_argument("--episodes", type=int, default=20000, help="TARGET actual completed training episodes (not vector steps)")\n    parser.add_argument("--episode-steps", type=int, default=1000, help="Max simulator steps PER episode; V103=900 is overridden only at runtime")\n    parser.add_argument("--validation-every-episodes", type=int, default=1000, help="Run held-out validation after each N completed TRAINING episodes")\n    parser.add_argument("--keep-model-snapshots", type=int, default=3, help="BenchMARL-like retention; independent best/latest/final files")'),
      ('parser.add_argument("--log-interval", type=int, default=1)','parser.add_argument("--log-interval", type=int, default=100)'),
      ('parser.add_argument("--horizon", type=int, default=None)','parser.add_argument("--horizon", type=int, default=None, help="Legacy alias; must agree with --episode-steps")'),
      ('parser.add_argument("--compile-networks", action=argparse.BooleanOptionalAction, default=True)','parser.add_argument("--compile-networks", action=argparse.BooleanOptionalAction, default=False)'),
      ('choices=["hybrid", "canonical_continuous"], default="hybrid"','choices=["hybrid", "canonical_continuous"], default="canonical_continuous"'),
      ('parser.add_argument("--save-validation-snapshots", action="store_true",','parser.add_argument("--save-validation-snapshots", action=argparse.BooleanOptionalAction, default=True,'),
      ('parser.add_argument("--validation-episodes", type=int, default=4)','parser.add_argument("--validation-episodes", type=int, default=100)'),
      ('parser.add_argument("--eval-episodes", type=int, default=0)','parser.add_argument("--eval-episodes", type=int, default=1000)'),
      ('parser.add_argument("--forensic-optimizer-log", action="store_true",','parser.add_argument("--forensic-optimizer-log", action=argparse.BooleanOptionalAction, default=True,'),
      ('parser.add_argument("--forensic-reward-log", action="store_true",','parser.add_argument("--forensic-reward-log", action=argparse.BooleanOptionalAction, default=True,'),
    ]
    for a,b in changes:s=replace_once(s,a,b)
    s=replace_once(s,'    args = parser.parse_args()\n    if args.validation_seed is None:',
      '''    args = parser.parse_args()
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
    if args.validation_seed is None:''')
    s=replace_once(s,'    if args.save_validation_snapshots and not args.eval_interval:',
        '    if args.save_validation_snapshots and not args.validation_every_episodes:')
    s=replace_once(s,'    if args.eval_interval:\n        if args.validation_episodes < 1',
        '    if args.validation_every_episodes:\n        if args.validation_episodes < 1')
    s=replace_once(s,'        "status": "RUNNING", "version": "V87", "envs": args.envs, "steps": args.steps,',
        '        "status": "RUNNING", "version": "V151", "scenario_lineage": "V103", "envs": args.envs, "steps": args.steps,\n        "train_episode_target":int(args.episodes),"episode_step_limit":int(args.episode_steps),\n        "validation_every_episodes":int(args.validation_every_episodes),"snapshot_keep_last":int(args.keep_model_snapshots),')
    s=replace_once(s,'        identity.update(v149_per_agent_alpha=bool(args.v149_per_agent_alpha))',
      '        identity.update(v149_per_agent_alpha=bool(args.v149_per_agent_alpha),\n            v151_train_episodes=int(args.episodes),v151_episode_steps=int(args.episode_steps),\n            v151_validation_every_episodes=int(args.validation_every_episodes),\n            v151_keep_model_snapshots=int(args.keep_model_snapshots))')
    s=replace_once(s,'        warmup_vector_steps=(max(args.batch_size,args.learning_starts)+args.envs-1)//args.envs',
      '''        # Approximate maximum SGD budget for cosine schedule; updates are counted exactly in logs.
        next_validation_episode=((len(ep_tracker.records["return"])//max(1,args.validation_every_episodes))+1)*max(1,args.validation_every_episodes)
        last_validated_episode=0 if not result.get("validation_history") else int(result["validation_history"][-1].get("training_episodes_completed",0))
        previous_episode_record_count=len(ep_tracker.records["return"])
        warmup_vector_steps=(max(args.batch_size,args.learning_starts)+args.envs-1)//args.envs''')
    s=replace_once(s,'            ep_tracker.record_step_world(world, rew, (term + trunc).clamp(max=1.0), t_reason)\n            world.auto_reset_gpu()',
      '''            ep_tracker.record_step_world(world, rew, (term + trunc).clamp(max=1.0), t_reason)
            completed_training_episodes=len(ep_tracker.records["return"])
            goal_reached=(completed_training_episodes >= args.episodes)
            result["training_episodes_completed"]=completed_training_episodes
            result["train_episode_overshoot"]=max(0,completed_training_episodes-args.episodes)
            world.auto_reset_gpu()''')
    s=replace_once(s,'            should_log = ((i + 1) % args.log_interval == 0 or i + 1 == args.steps)',
      '''            should_log = ((i + 1) % args.log_interval == 0 or i + 1 == args.steps or goal_reached)''')
    s=replace_once(s,'                step_result = {\n                    "vector_step": i + 1,',
      '''                new_returns=ep_tracker.records["return"][previous_episode_record_count:]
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
                    "vector_step": i + 1,''')
    s=replace_once(s,'            if args.eval_interval and ((i+1)%args.eval_interval==0 or i+1==args.steps):',
      '''            validation_due = bool(args.validation_every_episodes and
                (completed_training_episodes >= next_validation_episode or
                 (goal_reached and completed_training_episodes > last_validated_episode)))
            if validation_due:''')
    s=replace_once(s,'                row={"vector_step":i+1,',
      '''                row={"training_episodes_completed":completed_training_episodes,
                     "episode_step_limit":int(args.episode_steps),
                     "validation_episodes_requested":int(args.validation_episodes),
                     "vector_step":i+1,''')
    s=replace_once(s,'                    row["model_snapshot_bytes"]=snapshot_path.stat().st_size',
      '''                    row["model_snapshot_bytes"]=snapshot_path.stat().st_size
                    retained=sorted(snapshot_dir.glob("step*.pt"))
                    while len(retained)>args.keep_model_snapshots:
                        retained.pop(0).unlink()
                    row["model_snapshot_retention"]=int(args.keep_model_snapshots)
                    row["model_snapshot_retained_now"]=snapshot_path.is_file()''')
    s=replace_once(s,'                    result["best_validation_at_vector_step"]=i+1',
      '''                    result["best_validation_at_vector_step"]=i+1
                    result["best_validation_at_training_episode"]=completed_training_episodes
                last_validated_episode=completed_training_episodes
                next_validation_episode=((completed_training_episodes//args.validation_every_episodes)+1)*args.validation_every_episodes''')
    s=replace_once(s,'                result["last_full_state_size_bytes"]=info["size_bytes"]\n\n        sync_totals()',
      '''                result["last_full_state_size_bytes"]=info["size_bytes"]
            if goal_reached:
                break

        if len(ep_tracker.records["return"]) < args.episodes:
            raise RuntimeError("Training episode goal unmet by max vector steps: "+
                str(len(ep_tracker.records["return"]))+"/"+str(args.episodes))
        result["actual_training_vector_steps"]=int(result["world_steps"])
        result["actual_training_world_transitions"]=int(result["world_steps"])*int(args.envs)
        result["completed_episodes_at_target"]=len(ep_tracker.records["return"])
        sync_totals()''')
    s=replace_once(s,'        if args.eval_episodes > 0:\n            result["heldout_evaluation"] = evaluate_policy_heldout(\n                learner, args.scenario, args.scenario_set,',
      '''        if args.eval_episodes > 0:
            # BenchMARL-like selection protocol: freeze the best VALIDATION snapshot,
            # test it ONCE on heldout seeds. Final/last policy stored separately.
            selected=learner
            if best_checkpoint is not None:
                selected=learner_cls.load(best_checkpoint,device=args.learner_device)
            result["heldout_test_model_selection"]="best_validation" if best_checkpoint else "final_no_validation"
            result["heldout_test_checkpoint"]=str(best_checkpoint) if best_checkpoint else result.get("saved_checkpoint")
            result["heldout_evaluation"] = evaluate_policy_heldout(
                selected, args.scenario, args.scenario_set,''')
    # metadata: end-of-run retained snapshots
    s=replace_once(s,'        result["mission_snapshot"] = mission_snapshot(world)',
      '''        result["mission_snapshot"] = mission_snapshot(world)
        snap_dir=args.save_checkpoint.parent/(args.save_checkpoint.stem+".eval_snapshots")
        result["retained_validation_snapshots"]=[str(p) for p in sorted(snap_dir.glob("step*.pt"))]''')
    # Make new loop explicit metric names and forbid misleading time-limit semantics in logs.
    s=replace_once(s,'            "save_validation_snapshots":bool(args.save_validation_snapshots),',
      '''            "save_validation_snapshots":bool(args.save_validation_snapshots),
            "validation_every_training_episodes":int(args.validation_every_episodes),
            "episode_steps":int(args.episode_steps),
            "training_target_episodes":int(args.episodes),''')
    s=s.replace('V87 Pre-reset','V151 Pre-reset') if False else s
    ast.parse(s)
    target=repo/"scripts/gpu/run_v151_episode_rollout.py"
    if target.exists() and target.read_text()!=s:
        raise FileExistsError("V151 installed runner differs; never overwrite without audit")
    target.write_text(s)
    out={"source_sha256":original_sha,"generated_sha256":hashlib.sha256(s.encode()).hexdigest(),
         "generated_runner":str(target.relative_to(repo)),"v149_source_untouched":True,
         "line_count":len(s.splitlines()),"known_policy_debt":"new generated runner >500 lines (existing V149 likewise)"}
    return out
if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--repo",type=Path,required=True)
    cli.add_argument("--report",type=Path)
    a=cli.parse_args();r=build(a.repo)
    if a.report:a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))
