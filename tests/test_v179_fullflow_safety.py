"""V179 real production launcher/metrics/upload contracts, not mocked parse-only flags."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from scripts.gpu import v176_deferred_launch as launch
from scripts.gpu import v176_deferred_eval as deferred
from scripts.gpu import v176_tracking as tracking


ALL_GROUPS = (
    "return", "gcs_delivery_pct", "team_coverage_pct",
    "team_coverage_legal_pct", "gcs_delivered_coverage_pct",
    "gcs_delivered_coverage_legal_pct", "full15_success",
    "false_confirmed_cells", "safety_failed", "battery_pct",
    "length", "local_targets_found", "local_target_discovery_pct",
    "ds_uav_ignorance_legal_mean", "ds_gcs_ignorance_legal_mean",
)


def complete_eval(episodes=100, seed=100044):
    return {
        "deterministic": True, "eval_seed": seed,
        "completed_episodes": episodes, "eval_episodes_requested": episodes,
        "metrics": {
            name: {"count": episodes, "mean": 0.0, "std": 0.0,
                   "median": 0.0, "iqm": 0.0, "min": 0.0, "max": 0.0}
            for name in ALL_GROUPS
        },
        "episode_records": {name: [0.] * episodes for name in ALL_GROUPS},
    }


def test_actual_tracking_command_parses_without_conflicting_cli(tmp_path):
    args = launch.parse_args(["--algorithm", "matd3", "--offline-ok",
                              "--runs-dir", str(tmp_path)])
    p = launch.plan(args, "matd3", tmp_path / "run", "v179audit")
    cmd = p["tracking_command"]
    # Parsing actual supervisor command detects cross-module CLI drift.
    params = tracking.parse_args(cmd[2:])
    assert params.follow is True
    assert params.strict_hf is True
    assert params.complete_marker == tmp_path / "run" / "complete.marker"
    assert "--follow" not in cmd


@pytest.mark.parametrize("missing", ALL_GROUPS)
def test_evaluation_refuses_any_missing_reported_metric(missing):
    data = complete_eval()
    del data["metrics"][missing]
    with pytest.raises(ValueError, match="incomplete|missing"):
        deferred.validate_eval_result(data, episodes=100, seed=100044,
                                      require_local_ds=True)


def test_evaluation_checks_statistics_and_episode_records():
    result = complete_eval()
    assert deferred.validate_eval_result(result, episodes=100, seed=100044,
                                         require_local_ds=True)
    result["metrics"]["length"]["median"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        deferred.validate_eval_result(result, episodes=100, seed=100044,
                                      require_local_ds=True)
    result = complete_eval()
    del result["episode_records"]["return"]
    with pytest.raises(ValueError, match="episode|records|missing"):
        deferred.validate_eval_result(result, episodes=100, seed=100044,
                                      require_local_ds=True)


def test_tracking_startup_fails_if_tracker_dead(tmp_path):
    class Dead:
        def poll(self): return 2

    with pytest.raises(RuntimeError, match="Tracking|tracker"):
        launch.wait_for_tracking_ready(Dead(), tmp_path / "sink_status.json",
                                       timeout_seconds=0.05)


def test_tracking_startup_rejects_offline_sink_when_online_required(tmp_path):
    class Running:
        def poll(self): return None

    sink = tmp_path / "sink_status.json"
    sink.write_text(json.dumps({"wandb": "offline", "hf": "local_zip_only"}))
    with pytest.raises(RuntimeError, match="online"):
        launch.wait_for_tracking_ready(Running(), sink, timeout_seconds=0.05,
                                       require_online=True)
    assert launch.wait_for_tracking_ready(Running(), sink,
                                          timeout_seconds=0.05,
                                          require_online=False)["wandb"] == "offline"


def test_remote_delivery_incomplete_is_rejected():
    m = tracking.ParameterMirror.__new__(tracking.ParameterMirror)
    m.hf_api = object()
    m.state = {
        "shards": [{"stream": "progress", "uploaded": True},
                   {"stream": "test", "uploaded": False}],
        "errors": [{"stream": "test", "error_type": "ConnectionError"}],
        "model_uploads": [],
    }
    m.result = Path("/does-not-exist")
    m.a = SimpleNamespace(upload_models=False)
    with pytest.raises(RuntimeError, match="Hugging Face|HF|upload"):
        m.assert_complete_delivery()
    m.state["shards"][1]["uploaded"] = True
    assert m.assert_complete_delivery() is None


def test_offline_mirror_does_not_claim_remote_upload():
    m = tracking.ParameterMirror.__new__(tracking.ParameterMirror)
    m.hf_api = None
    m.state = {"shards": [{"stream": "test", "uploaded": False}],
               "errors": [], "model_uploads": []}
    m.a = SimpleNamespace(upload_models=False)
    assert m.assert_complete_delivery() is None

def test_retries_transient_hf_upload_during_training(tmp_path):
    class FlakyHf:
        attempts=0
        def upload_file(self, **kwargs):
            self.attempts+=1
            if self.attempts==1:
                raise ConnectionError("fake temporary disconnect")
            return SimpleNamespace(oid="uploaded-fixture")

    m=tracking.ParameterMirror.__new__(tracking.ParameterMirror)
    m.label="V157"
    m.a=SimpleNamespace(algorithm="matd3",hf_repo="fixture/repo",
                        strict_hf=True,upload_models=False)
    m.store=tmp_path
    m.state_path=tmp_path/"state.json"
    blob=b"fake valid local zip"
    p=tmp_path/"progress.zip"
    p.write_bytes(blob)
    from scripts.gpu.v151_tracking import digest
    m.state={"shards":[{"stream":"progress","name":p.name,
                        "sha256":digest(blob),"path":"runs/test/progress.zip",
                        "uploaded":False}],"errors":[],"model_uploads":[]}
    m.hf_api=FlakyHf()
    m._sync_hf_pending()
    assert m.a.strict_hf is True
    assert not m.state["shards"][0]["uploaded"]
    assert m.state["errors"][-1]["error_type"]=="ConnectionError"
    with pytest.raises(RuntimeError,match="upload incomplete"):
        m.assert_complete_delivery()
    m._sync_hf_pending()
    assert m.state["shards"][0]["uploaded"]
    m.assert_complete_delivery()


def test_kaggle_notebook_is_valid_new_launcher_not_legacy_copy(tmp_path):
    import json
    root=Path(__file__).resolve().parents[1]
    from scripts.maintenance.export_v179_kaggle_notebook import export
    generated=tmp_path/"UAV_V179_FULLFLOW_KAGGLE_UI.ipynb"
    export(generated)
    nb=json.loads(generated.read_text())
    assert not (root/"notebooks/UAV_V179_FULLFLOW_KAGGLE_UI.ipynb").exists()
    assert nb["nbformat"]==4
    source="\n".join("".join(c["source"]) for c in nb["cells"])
    assert "v176_deferred_launch.py" in source
    assert "experiment/v179-fullflow-safety-kaggle-vast-20261130" in source
    assert "UserSecretsClient" in source
    assert "RUN_FULL_FLOW = False" in source
    assert "ALGORITHM = \"matd3\"" in source
    assert "POST_ONLY_RUN_DIR" in source
    for c in nb["cells"]:
        if c["cell_type"]=="code":
            compile("".join(c["source"]),"Kaggle V179 notebook","exec")

def test_completed_run_requires_every_validation_actor_upload(tmp_path):
    from scripts.gpu.v151_tracking import journal_path
    model=tmp_path/"model.best.pt"
    model.write_bytes(b"dummy")
    result=tmp_path/"result.json"
    result.write_text(json.dumps({
        "deferred_evaluation":{"status":"COMPLETE"},
        "best_validation_checkpoint":str(model),
        "saved_checkpoint":str(model)}))
    journal=journal_path(result,"validation")
    journal.write_text(json.dumps({
        "vector_step":100,"model_snapshot_path":str(tmp_path/"actors/actor_step00000100.pt"),
        "model_snapshot_sha256":"sha-actor"})+"\n")
    m=tracking.ParameterMirror.__new__(tracking.ParameterMirror)
    m.hf_api=object()
    m.result=result
    m.a=SimpleNamespace(upload_models=True)
    m.state={"shards":[{"uploaded":True}],
             "model_uploads":[{"label":"best","sha256":"sha-best"},
                              {"label":"final","sha256":"sha-final"}]}
    with pytest.raises(RuntimeError,match="validation Actor upload incomplete"):
        m.assert_complete_delivery()
    m.state["model_uploads"].append({"label":"step00000100","sha256":"sha-actor"})
    m.assert_complete_delivery()


def test_validation_checkpoint_upload_retries_network_failure(tmp_path):
    from scripts.gpu.v151_tracking import digest, journal_path
    class Unreliable:
        count=0
        def upload_file(self,**kw):
            self.count+=1
            if self.count==1:raise ConnectionError("simulate intermittent HF")
            return SimpleNamespace(oid="remote123")
    model=tmp_path/"actor_step00000100.pt"
    model.write_bytes(b"fake actor snapshot")
    result=tmp_path/"result.json"
    journal_path(result,"validation").write_text(json.dumps({
        "vector_step":100,"model_snapshot_path":str(model),
        "model_snapshot_sha256":digest(model.read_bytes())})+"\n")
    m=tracking.ParameterMirror.__new__(tracking.ParameterMirror)
    m.label="V157"
    m.hf_api=Unreliable()
    m.result=result
    m.a=SimpleNamespace(upload_models=True,algorithm="matd3",
                        hf_repo="test/dataset",run_id="testrun",seed=44)
    m.store=tmp_path
    m.state_path=tmp_path/"state.json"
    m.state={"shards":[],"errors":[],"model_uploads":[]}
    m._sync_checkpoint_snapshots()
    assert m.state["errors"][-1]["error_type"]=="ConnectionError"
    assert not m.state["model_uploads"]
    m._sync_checkpoint_snapshots()
    assert m.state["model_uploads"][0]["label"]=="step00000100"
