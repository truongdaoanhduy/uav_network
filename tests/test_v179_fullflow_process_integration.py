"""V179 supervisor behavioral E2E: real OS child processes, synthetic Trainer/Evaluator.

Does NOT represent an RL rollout or a live remote W&B/HF upload.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import pytest
from scripts.gpu import v176_deferred_launch as launch


def _fake_plan(args, alg, folder, runid, *, tracker_fails=False):
    # Called by real subprocess.Popen, with real exit codes and journal files.
    sink = folder/"result.v157_tracking"/"sink_status.json"
    mark = folder/"complete.marker"
    result=folder/"result.json"
    observed=folder/"trainer.invoked"
    tracker_code = (
        "from pathlib import Path;import sys,time,json;"
        "sink=Path(sys.argv[1]);mark=Path(sys.argv[2]);"
        "sink.parent.mkdir(parents=True,exist_ok=True);"
        "sink.write_text(json.dumps({'wandb':'offline','hf':'local_zip_only'}));"
        "\nwhile not mark.exists():time.sleep(.01)\n"
    )
    if tracker_fails:
        tracker_code="import sys;sys.exit(2)"
    trainer_code=(
        "from pathlib import Path;import sys,json,time;"
        "Path(sys.argv[1]).write_text('yes');"
        "Path(sys.argv[2]).write_text(json.dumps({'status':'V84_ROLLOUT_COMPLETED'}));"
        "time.sleep(.09)"
    )
    evaluator_code=(
        "from pathlib import Path;import sys,json;"
        "r=Path(sys.argv[1]);d=json.loads(r.read_text());"
        "d['deferred_evaluation']={'status':'COMPLETE'};"
        "d['heldout_evaluation']={'completed_episodes':1000};"
        "r.write_text(json.dumps(d))"
    )
    return {
      "run_id":runid,"algorithm":alg,"seed":args.seed,"output_dir":str(folder),
      "tracking_command":[sys.executable,"-c",tracker_code,str(sink),str(mark)],
      "training_command":[sys.executable,"-c",trainer_code,str(observed),str(result)],
      "post_training_command":[sys.executable,"-c",evaluator_code,str(result)],
    }


def test_supervisor_reaches_complete_only_after_tracker_success(tmp_path,monkeypatch):
    args=launch.parse_args(["--algorithm","matd3","--offline-ok",
                           "--runs-dir",str(tmp_path),"--resource-poll-sec","0.2"])
    args.execute=True
    monkeypatch.setattr(launch,"plan",_fake_plan)
    assert launch._run_one(args,"matd3")==0
    folder=next(tmp_path.glob("v176_matd3*"))
    state=json.loads((folder/"supervisor_result.json").read_text())
    assert state["training_exit_code"]==0
    assert state["post_training_exit_code"]==0
    assert state["tracking_exit_code"]==0
    assert state["fullflow_complete"] is True
    assert (folder/"trainer.invoked").exists()
    assert (folder/"complete.marker").exists()


def test_supervisor_never_launches_training_if_tracker_crashes(tmp_path,monkeypatch):
    args=launch.parse_args(["--algorithm","matd3","--offline-ok",
                           "--runs-dir",str(tmp_path)])
    args.execute=True
    monkeypatch.setattr(launch,"plan",
                        lambda a,b,c,d:_fake_plan(a,b,c,d,tracker_fails=True))
    assert launch._run_one(args,"matd3")==1
    folder=next(tmp_path.glob("v176_matd3*"))
    state=json.loads((folder/"supervisor_result.json").read_text())
    assert state["fullflow_complete"] is False
    assert state["tracking_exit_code"]==2
    assert state["training_exit_code"] is None
    assert not (folder/"trainer.invoked").exists()

def test_recover_completed_training_only_replays_post_stage(tmp_path,monkeypatch):
    from scripts.gpu import v179_post_recovery
    from scripts.gpu.v176_deferred_eval import CORE_EVAL_METRICS, DS_EVAL_METRICS
    folder=tmp_path/"original_run"
    folder.mkdir()
    args=launch.parse_args(["--algorithm","matd3","--offline-ok",
                            "--runs-dir",str(tmp_path),"--resume-post-training",
                            str(folder),"--execute"])
    runid="v176synthetic"
    original_plan=_fake_plan(args,"matd3",folder,runid)
    original_plan["scenario_sha256"]=launch.canonical.SCENARIO_SHA
    original_plan.update(envs=args.envs,batch_size=args.batch_size,
                         replay_capacity=args.replay_capacity)
    (folder/"execution_plan.json").write_text(json.dumps(original_plan))
    names=CORE_EVAL_METRICS+DS_EVAL_METRICS
    metric={k:{"mean":0.0,"std":0.0,"iqm":0.0,"median":0.0,
               "min":0.0,"max":0.0,"count":1000} for k in names}
    result={"status":"V84_ROLLOUT_COMPLETED","algorithm":"matd3","seed":44,
            "train_episode_target":20000,"training_episodes_completed":20000,
            "deferred_actor_snapshots_complete":True,
            "deferred_actor_dir":str(folder/"actors"),"world_steps":20000,
            "ds_metrics_required":True,
            "deferred_evaluation":{"status":"COMPLETE"},
            "heldout_evaluation":{"deterministic":True,"eval_seed":200044,
                "completed_episodes":1000,"eval_episodes_requested":1000,
                "metrics":metric}}
    (folder/"result.json").write_text(json.dumps(result))
    monkeypatch.setattr(launch,"plan",_fake_plan)
    monkeypatch.setattr(launch.canonical,"frozen_pin_checks",lambda:{"fixture":True})
    monkeypatch.setattr(launch.canonical,"preflight",lambda a:None)
    monkeypatch.setattr("scripts.gpu.v176_actor_bank.read_manifest",lambda *a,**k:None)
    assert v179_post_recovery.recover(args,launch)==0
    summary=json.loads((folder/"post_recovery_result.json").read_text())
    assert summary["fullflow_complete"] is True
    assert summary["training_reexecuted"] is False
    assert not (folder/"trainer.invoked").exists()
    assert (folder/"complete.marker").exists()
    assert json.loads((folder/"result.json").read_text())==result


def test_recovery_refuses_incomplete_training_before_launch(tmp_path):
    from scripts.gpu import v179_post_recovery
    f=tmp_path/"incomplete"
    f.mkdir()
    (f/"execution_plan.json").write_text("{}")
    (f/"result.json").write_text(json.dumps({"status":"FAIL","algorithm":"matd3"}))
    args=launch.parse_args(["--algorithm","matd3","--offline-ok",
                            "--resume-post-training",str(f),"--execute"])
    with pytest.raises(ValueError,match="incompatible|Incompatible"):
        v179_post_recovery.recover(args,launch)
    assert not (f/"recovery.tracking.log").exists()
