"""Recover deferred validation/test after fully completed training, not training itself."""
from __future__ import annotations
import argparse,json,os,subprocess,time
from pathlib import Path

def recover(args, supervisor):
    folder=args.resume_post_training.resolve()
    result=folder/"result.json"
    execution=folder/"execution_plan.json"
    if not folder.is_dir() or not result.is_file() or not execution.is_file():
        raise FileNotFoundError("Recovery requires original completed Training run")
    old=json.loads(execution.read_text())
    data=json.loads(result.read_text())
    if (old.get("algorithm")!=args.algorithm or old.get("seed")!=args.seed or
        Path(old.get("output_dir","")).resolve()!=folder or
        old.get("scenario_sha256")!=supervisor.canonical.SCENARIO_SHA or
        old.get("envs")!=args.envs or old.get("batch_size")!=args.batch_size or
        old.get("replay_capacity")!=args.replay_capacity or
        data.get("status")!="V84_ROLLOUT_COMPLETED" or
        data.get("algorithm")!=args.algorithm or
        data.get("seed")!=args.seed or
        data.get("train_episode_target")!=20000 or
        data.get("training_episodes_completed",0)<20000 or
        not data.get("deferred_actor_snapshots_complete")):
        raise ValueError("Original completed Training contract incompatible")
    from scripts.gpu.v176_actor_bank import read_manifest
    read_manifest(Path(data["deferred_actor_dir"]),required_final_step=int(data["world_steps"]))
    check=argparse.Namespace(**vars(args))
    check.execute=False
    supervisor.canonical.preflight(check)
    if not all(supervisor.canonical.frozen_pin_checks().values()):
        raise RuntimeError("Frozen code hash mismatch")
    plan=supervisor.plan(args,args.algorithm,folder,old["run_id"])
    marker=folder/"complete.marker"
    sink=folder/"result.v157_tracking"/"sink_status.json"
    marker.unlink(missing_ok=True)
    sink.unlink(missing_ok=True)
    env=os.environ.copy()
    root=supervisor.ROOT
    env["PYTHONPATH"]=os.pathsep.join((str(root),str(root/"research/zhang_xue/src"),env.get("PYTHONPATH","")))
    status=dict(run_id=old["run_id"],algorithm=args.algorithm,training_reexecuted=False,fullflow_complete=False)
    with (folder/"recovery.tracking.log").open("a") as mt,(folder/"recovery.evaluation.log").open("a") as me:
        tracker=subprocess.Popen(plan["tracking_command"],cwd=root,env=env,stdout=mt,stderr=subprocess.STDOUT)
        evaluator=None
        try:
            status["tracking_sink_status"]=supervisor.wait_for_tracking_ready(
                tracker,sink,timeout_seconds=args.tracking_ready_timeout_sec,
                require_online=not args.offline_ok)
            if data.get("deferred_evaluation",{}).get("status")!="COMPLETE":
                evaluator=subprocess.Popen(plan["post_training_command"],cwd=root,env=env,
                                           stdout=me,stderr=subprocess.STDOUT)
                while evaluator.poll() is None:
                    if tracker.poll() is not None:
                        raise RuntimeError("Tracker exited during recovered Val/Test")
                    time.sleep(args.resource_poll_sec)
                if evaluator.wait()!=0:
                    raise RuntimeError("Recovered Val100/Test1000 failed")
                data=json.loads(result.read_text())
            from scripts.gpu.v176_deferred_eval import validate_eval_result
            validate_eval_result(data["heldout_evaluation"],episodes=1000,seed=args.seed+200000,
                                 require_local_ds=bool(data.get("ds_metrics_required",False)))
            if data.get("deferred_evaluation",{}).get("status")!="COMPLETE":
                raise RuntimeError("Recovered heldout evaluation not COMPLETE")
            marker.write_text("COMPLETE Val100 best Test1000\n")
            tracker.wait(timeout=args.tracking_finish_timeout_sec)
            if tracker.returncode!=0:
                raise RuntimeError("Recovered W&B/HF mirror nonzero exit")
            status["fullflow_complete"]=True
        except Exception as exc:
            status.update(error_type=type(exc).__name__,error=str(exc))
        finally:
            if evaluator is not None and evaluator.poll() is None:
                evaluator.terminate()
                try:evaluator.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    evaluator.kill();evaluator.wait(timeout=5)
            if tracker.poll() is None:
                tracker.terminate()
                try:tracker.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    tracker.kill();tracker.wait(timeout=5)
            status["tracking_exit_code"]=tracker.returncode
            (folder/"post_recovery_result.json").write_text(json.dumps(status,indent=2)+"\n")
    print(json.dumps(status,indent=2),flush=True)
    return 0 if status["fullflow_complete"] else 1
