"""D1-C01: --config must never silently ignore scientific CLI flags."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/gpu/train_one_hop_power_v365.py"


def _legacy_json(tmp_path):
    data = json.loads(
        (ROOT / "configs/v371_fair100mw_hello110_actor90.json").read_text()
    )
    data.update(
        enabled=True, envs=1, steps=2, batch_size=2,
        learning_starts=1, updates_per_step=0,
    )
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(data))
    return path


def _run(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )


def test_config_rejects_explicit_scientific_cli_flags_without_silent_run(tmp_path):
    config = _legacy_json(tmp_path)
    out = tmp_path / "should_not_exist.json"
    proc = _run(
        "--config", config,
        "--hello-frame-bytes=82",
        "--power-mode", "learned_both",
        "--output", out,
    )
    assert proc.returncode == 2, proc.stderr[-1200:]
    assert "scientific CLI flags cannot be combined with --config" in proc.stderr
    assert "--hello-frame-bytes" in proc.stderr
    assert "--power-mode" in proc.stderr
    assert not out.exists()


def test_config_with_operational_output_path_still_runs(tmp_path):
    config = _legacy_json(tmp_path)
    out = tmp_path / "valid_output.json"
    proc = _run("--config", config, "--output", out)
    assert proc.returncode == 0, proc.stderr[-1200:]
    result = json.loads(out.read_text())
    assert result["hello_frame_bytes"] == 110
    assert result["actor_obs_dim"] == 90
    assert result["neighbor82_v377"] is False

@pytest.mark.parametrize(
    "science_args",
    [
        ("--envs", "1"),
        ("--seed=44",),
        ("--steps", "2"),
        ("--power-mode", "fixed_hello_learn_data"),
        ("--neighbor82-v377",),
        ("--actor-obs-mode", "compact90"),
        ("--max-learned-power-w", "0.1"),
        ("--max-events-per-step", "16384"),
    ],
)
def test_each_explicit_science_flag_fails_closed_even_if_value_matches_json(
    tmp_path, science_args
):
    config = _legacy_json(tmp_path)
    proc = _run("--config", config, *science_args)
    assert proc.returncode == 2, proc.stderr[-1200:]
    assert "scientific CLI flags cannot be combined with --config" in proc.stderr


def test_operational_learner_device_is_not_rejected(tmp_path):
    config = _legacy_json(tmp_path)
    out = tmp_path / "device_output.json"
    proc = _run("--config", config, "--learner-device", "cpu", "--output", out)
    assert proc.returncode == 0, proc.stderr[-1200:]
    assert out.exists()


def test_abbreviated_science_flag_is_not_silently_accepted(tmp_path):
    config = _legacy_json(tmp_path)
    proc = _run("--config", config, "--hello-frame-byt", "110")
    assert proc.returncode == 2
    assert "unrecognized arguments" in proc.stderr
