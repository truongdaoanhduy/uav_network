"""Acceptance tests for the dedicated V279 three-DS-map training entrypoint."""
from pathlib import Path
import importlib.util
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/gpu/run_v279_ds_lean353.py"


def _load_launcher():
    spec = importlib.util.spec_from_file_location("v279_ds353", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_command_locks_three_ds_maps_and_xy_without_age_location():
    module = _load_launcher()
    cmd = module.build_command(["--algorithm", "matd3", "--envs", "2", "--output", "test.json"])
    assert cmd[0] == sys.executable
    assert Path(cmd[1]).name == "run_v81_real_rollout.py"
    assert cmd.count("--actor-observation-mode") == 1
    assert cmd[cmd.index("--actor-observation-mode") + 1] == "ds_lean353"
    assert cmd[cmd.index("--baseline-mode") + 1] == "canonical_continuous"
    assert cmd[cmd.index("--replay-action-mode") + 1] == "raw"
    assert "scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml" in cmd[cmd.index("--scenario") + 1]
    assert "--allow-experimental-physics" not in cmd  # user must explicitly acknowledge


@pytest.mark.parametrize("flag", ["--actor-observation-mode", "--baseline-mode", "--replay-action-mode", "--scenario", "--learner-config", "--resume"])
def test_launcher_blocks_override_of_frozen_scientific_design(flag):
    module = _load_launcher()
    with pytest.raises(ValueError):
        module.build_command(["--algorithm", "masac", flag, "full553", "--output", "test.json"])


def test_cli_dry_run_is_explicit_and_does_not_run_training():
    cmd = [sys.executable, str(LAUNCHER), "--dry-run", "--algorithm", "masac", "--output", "result.json"]
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=20)
    assert proc.returncode == 0, proc.stderr
    assert "--actor-observation-mode ds_lean353" in proc.stdout
    assert "--baseline-mode canonical_continuous" in proc.stdout


@pytest.mark.parametrize("algorithm", ["matd3", "masac"])
def test_entrypoint_actual_cpu_updates_and_eval_remain_353(tmp_path, algorithm):
    """Prove real runner/replay/learner/heldout receives the selected 353-D input."""
    output = tmp_path / f"{algorithm}_v279_cpu.json"
    cmd = [
        sys.executable, str(LAUNCHER),
        "--algorithm", algorithm, "--allow-experimental-physics",
        "--world-device", "cpu", "--learner-device", "cpu",
        "--envs", "2", "--steps", "3", "--horizon", "5",
        "--batch-size", "2", "--learning-starts", "2",
        "--replay-capacity", "16", "--updates-per-step", "1",
        "--eval-episodes", "1", "--eval-seed", "55",
        "--output", str(output),
    ]
    import os
    import json

    environment = os.environ.copy()
    environment["PYTHONPATH"] = ".:src:research/zhang_xue/src"
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True,
                          env=environment, timeout=90)
    assert proc.returncode == 0, proc.stderr[-1500:]
    result = json.loads(output.read_text())
    assert result["actor_observation_mode"] == "ds_lean353"
    assert result["actor_observation_dim"] == 353
    assert result["updates"] > 0 and result["learning_updates_executed"]
    assert result["integration_pass"] and result["safety_gate_pass"]
    assert result["heldout_evaluation"]["eval_episodes_requested"] == 1
