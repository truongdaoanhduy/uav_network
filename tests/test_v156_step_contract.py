"""V156: V103 has 900 steps, and neither launcher may silently turn it into 1000."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
V103 = ROOT / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"
from scripts.gpu.v156_step_contract import configured_episode_steps, resolve_episode_steps
from scripts.gpu.v155_cli.v151 import parse_and_validate_args


def _parse_runner(monkeypatch, tmp_path, *extra):
    args = ["runner", "--algorithm", "masac", "--output", str(tmp_path / "unused.json"), *extra]
    monkeypatch.setattr(sys, "argv", args)
    return parse_and_validate_args(ROOT, "V156 test")


def test_yaml_defines_900_steps_not_runner_default():
    assert configured_episode_steps(V103) == 900
    assert resolve_episode_steps(V103, None) == 900
    assert resolve_episode_steps(V103, 900) == 900


def test_old_1000_step_override_blocked_before_execution():
    with pytest.raises(ValueError, match="900.*1000"):
        resolve_episode_steps(V103, 1000)
    with pytest.raises(ValueError, match="scenario-frozen"):
        resolve_episode_steps(V103, 900, ["pd=0.95"])


def test_runner_defaults_to_yaml_without_runtime_horizon(monkeypatch, tmp_path):
    args = _parse_runner(monkeypatch, tmp_path)
    assert args.episode_steps == 900
    assert args.horizon is None
    assert args.steps == ((args.episodes + args.envs - 1) // args.envs) * 900


def test_runner_explicit_900_and_deprecated_alias(monkeypatch, tmp_path):
    args = _parse_runner(monkeypatch, tmp_path, "--episode-steps", "900")
    assert args.episode_steps == 900 and args.horizon is None
    args = _parse_runner(monkeypatch, tmp_path, "--horizon", "900")
    assert args.episode_steps == 900 and args.horizon is None


@pytest.mark.parametrize("extra", [
    ["--episode-steps", "1000"],
    ["--horizon", "1000"],
    ["--scenario-set", "safety_horizon_s=1000"],
    ["--episode-steps", "900", "--horizon", "1000"],
])
def test_runner_rejects_drift(monkeypatch, tmp_path, extra):
    with pytest.raises(SystemExit) as error:
        _parse_runner(monkeypatch, tmp_path, *extra)
    assert error.value.code == 2
    assert not (tmp_path / "unused.json").exists()


def test_launcher_plan_defaults_to_yaml_900(tmp_path):
    cmd = [sys.executable, str(ROOT / "scripts/gpu/v151_launch.py"),
           "--algorithm", "masac", "--offline-ok", "--runs-dir", str(tmp_path)]
    cp = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=25)
    assert cp.returncode == 0, cp.stderr
    plan = json.loads(cp.stdout)
    assert plan["max_episode_steps"] == 900
    ix = plan["training_command"].index("--episode-steps")
    assert plan["training_command"][ix + 1] == "900"
    assert not list(tmp_path.glob("v151_*"))


def test_launcher_1000_refused_without_start(tmp_path):
    cmd = [sys.executable, str(ROOT / "scripts/gpu/v151_launch.py"),
           "--algorithm", "masac", "--episode-steps", "1000",
           "--runs-dir", str(tmp_path)]
    cp = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=25)
    assert cp.returncode == 2
    assert "900" in cp.stderr and "1000" in cp.stderr
    assert not list(tmp_path.glob("v151_*"))


def test_cpu_step_counter_and_episode_stop_are_separate():
    """No RNG, reward or network physics is altered by the V156 CLI change."""
    import numpy as np
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv

    def run(limit):
        cfg = load_scenario(V103)
        cfg.safety_horizon_s = limit
        env = ZhangXue7NodePacketEnv(cfg, seed=44)
        _obs, _state, mask = env.reset(seed=44)
        sequence = []
        for _ in range(limit):
            action = np.zeros((6, 2), dtype=np.float32)
            comm = np.where(mask[:, 1], 1, 0).astype(np.int32)
            _obs, _state, mask, reward, terminated, truncated, info = env.step(action, comm)
            sequence.append((env.t, terminated, truncated))
            if terminated or truncated:
                break
        return sequence

    short, long = run(3), run(4)
    assert short == [(1, False, False), (2, False, False), (3, False, True)]
    assert long == [(1, False, False), (2, False, False), (3, False, False), (4, False, True)]
