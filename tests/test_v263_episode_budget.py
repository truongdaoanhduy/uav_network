"""20,000 actual completed episodes, not 20,000 environment vector steps."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/gpu/run_v81_real_rollout.py"
SCENARIO = ROOT / "research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml"


def launch(tmp_path, target: int, cap: int, *, validate=False):
    prefix = tmp_path / f"episode_budget_{target}_{cap}"
    cmd = [
        sys.executable, str(RUNNER), "--algorithm", "matd3",
        "--matd3-actor-hidden-bn",
        "--scenario", str(SCENARIO),
        "--learner-config", "configs/learners/v85_canonical_matd3_masac_baseline.yaml",
        "--baseline-mode", "canonical_continuous", "--replay-action-mode", "raw",
        "--allow-experimental-physics", "--world-device", "cpu", "--learner-device", "cpu",
        "--envs", "4", "--batch-size", "4", "--learning-starts", "4",
        "--replay-capacity", "16", "--updates-per-step", "1",
        "--seed", "44", "--horizon", "3", "--steps", str(cap),
        "--target-episodes", str(target), "--log-interval", "5",
        "--eval-interval", "99" if validate else "0",
        "--validation-episodes", "1", "--validation-seed", "20044",
        "--eval-episodes", "0", "--save-checkpoint", str(prefix) + ".pt",
        "--output", str(prefix) + ".json",
    ]
    proc = subprocess.run(
        cmd, cwd=ROOT, text=True, capture_output=True, timeout=90,
        env={**os.environ, "PYTHONPATH": ".:src:research/zhang_xue/src",
             "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
             "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""},
    )
    report_path = prefix.with_suffix(".json")
    return proc, json.loads(report_path.read_text()) if report_path.exists() else None, prefix


def test_budget_stops_at_actual_completed_episodes_and_keeps_final_progress(tmp_path):
    pytest.importorskip("warp")
    proc, result, prefix = launch(tmp_path, 5, 9, validate=True)
    assert proc.returncode == 0, proc.stderr[-1600:] + proc.stdout[-500:]
    assert result["status"] == "V84_ROLLOUT_COMPLETED"
    assert result["stop_reason"] == "episode_target"
    assert result["target_episodes"] == 5
    assert result["episode_target_met"] is True
    # 4 vector envs; at horizon 3, 4 episodes end at each 3rd vector step.
    assert result["episodes_ended_total"] == 8
    assert result["world_steps"] == 6 < result["steps"] == 9
    assert result["max_episode_steps"] == 3
    assert result["true_transition_count"] == 24
    assert result["updates"] == 6
    assert result["completed_episodes_summary"]["metrics"]["return"]["count"] == 8
    progress = [json.loads(x) for x in prefix.with_suffix(".progress.jsonl").read_text().splitlines()]
    assert [x["vector_step"] for x in progress] == [5, 6]
    assert progress[-1]["cumulative_episode_count"] == 8
    assert [x["vector_step"] for x in result["validation_history"]] == [6]
    assert prefix.with_name(prefix.name + ".best.pt").is_file()
    assert prefix.with_suffix(".pt").is_file()


def test_budget_fail_closed_when_cap_is_reached_before_goal(tmp_path):
    pytest.importorskip("warp")
    proc, result, prefix = launch(tmp_path, 9, 6)
    assert proc.returncode == 1
    assert result["status"] == "FAIL"
    assert result["episode_target_met"] is False
    assert result["episodes_ended_total"] == 8
    assert result["world_steps"] == 6
    assert "Episode goal not reached" in result["error"]
    assert not prefix.with_suffix(".pt").exists()


def test_budget_rejects_negative_or_mathematically_impossible_goal(tmp_path):
    for target in (-1, 25):
        proc, result, _ = launch(tmp_path, target, 6)
        assert proc.returncode != 0
        assert "invalid episode goal" in proc.stderr
        assert result is None


def test_step_only_mode_remains_available_and_unchanged(tmp_path):
    pytest.importorskip("warp")
    proc, result, _ = launch(tmp_path, 0, 4)
    assert proc.returncode == 0, proc.stderr[-1200:]
    assert result["stop_reason"] == "vector_step_cap"
    assert result["target_episodes"] == 0
    assert result["episode_target_met"] is True
    assert result["world_steps"] == 4
    assert result["episodes_ended_total"] == 4


def test_full_state_identity_rejects_changed_episode_goal():
    from scripts.gpu.p02_run_state import assert_resume_compatible
    with pytest.raises(ValueError, match="target_episodes"):
        assert_resume_compatible({"target_episodes": 20000}, {"target_episodes": 16000})
    with pytest.raises(ValueError, match="target_episodes"):
        assert_resume_compatible({"target_episodes": 20000}, {})
