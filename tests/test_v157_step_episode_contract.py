"""User-facing V157 interface: --steps is horizon and --episodes counts episodes."""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "research/zhang_xue/configs"
V103 = BASE / "scenario_v103_ds_only_1km.yaml"
V157 = BASE / "scenario_v157_ds_only_1km_step1000.yaml"


def _plans(*params, runs_dir=None):
    args = [sys.executable, str(ROOT / "scripts/gpu/v157_launch.py"),
            "--algorithm", "both", "--offline-ok", *params]
    if runs_dir is not None:
        args.extend(["--runs-dir", str(runs_dir)])
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    decoder = json.JSONDecoder()
    i = 0
    values = []
    while i < len(proc.stdout):
        while i < len(proc.stdout) and proc.stdout[i].isspace():
            i += 1
        if i < len(proc.stdout):
            obj, i = decoder.raw_decode(proc.stdout, i)
            values.append(obj)
    assert len(values) == 2
    return values


def test_v157_changes_only_episode_limit_not_any_physics():
    from zhang_xue.configuration.loader import load_scenario
    from scripts.gpu.v156_step_contract import configured_episode_steps
    before = dataclasses.asdict(load_scenario(V103))
    after = dataclasses.asdict(load_scenario(V157))
    delta = {k for k in before if before[k] != after[k]}
    assert delta == {"safety_horizon_s"}, delta
    assert configured_episode_steps(V103) == 900
    assert configured_episode_steps(V157) == 1000


@pytest.mark.parametrize("requested,episodes", [([], 20000), (["--steps", "1000", "--episodes", "20"], 20),
                                               (["--step", "1000", "--episode", "3"], 3)])
def test_step_is_episode_horizon_and_episode_count_separate(tmp_path,requested,episodes):
    plans = _plans(*requested, runs_dir=tmp_path)
    assert [p["algorithm"] for p in plans] == ["masac", "matd3"]
    for p in plans:
        assert (p["steps"], p["episodes"]) == (1000, episodes)
        assert p["scenario_version"] == "V157"
        assert p["max_episode_steps"] == 1000
        assert p["training_target_episodes"] == episodes
        assert p["internal_vector_step_ceiling"] == ((episodes + 1023) // 1024) * 1000
        cmd = p["training_command"]
        assert cmd[cmd.index("--episode-steps")+1] == "1000"
        assert "scenario_v157_ds_only_1km_step1000.yaml" in cmd[cmd.index("--scenario")+1]
    assert not list(tmp_path.glob("v157_*")), "dry-run must not start training"


def test_900_step_request_rejected_with_1000_step_yaml(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/gpu/v157_launch.py"),
         "--algorithm", "masac", "--steps", "900", "--episodes", "2",
         "--offline-ok", "--runs-dir", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 2
    assert "900" in proc.stderr and "1000" in proc.stderr
    assert not list(tmp_path.glob("v157_*"))


def test_internal_runner_read_new_scenario_and_label_correctly(monkeypatch,tmp_path):
    from scripts.gpu.v155_cli.v151 import parse_and_validate_args, build_initial_result
    monkeypatch.setattr(sys, "argv", ["rollout", "--algorithm", "masac",
        "--scenario", str(V157), "--episodes", "20", "--episode-steps", "1000",
        "--output", str(tmp_path/"result.json")])
    args = parse_and_validate_args(ROOT, "V157 underlying rollout")
    assert args.episode_steps == 1000
    assert args.steps == 1000  # INTERNAL max vector steps for 20 episodes over 1024 envs
    assert args.horizon is None
    result = build_initial_result(args)
    assert result["scenario_lineage"] == "V157"
    assert result["episode_step_limit"] == 1000
    assert result["train_episode_target"] == 20


def test_internal_runner_preserves_old_v103_label_and_limit(monkeypatch,tmp_path):
    from scripts.gpu.v155_cli.v151 import parse_and_validate_args, build_initial_result
    monkeypatch.setattr(sys, "argv", ["rollout", "--algorithm", "masac",
        "--scenario", str(V103), "--episodes", "20", "--episode-steps", "900",
        "--output", str(tmp_path/"result.json")])
    args = parse_and_validate_args(ROOT, "V103 under original semantics")
    assert build_initial_result(args)["scenario_lineage"] == "V103"
    assert args.episode_steps == 900
