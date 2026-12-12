"""Contracts for the repository-level V399R1 E2E launcher (no heavy training)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_e2e.py"


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(LAUNCHER), *args],
                          cwd=ROOT, text=True, capture_output=True, timeout=15)


def plan(*args: str) -> dict:
    proc = cli(*args)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    return json.loads(proc.stdout)


def test_default_is_real_cpu_world_and_matd3(tmp_path: Path) -> None:
    out = tmp_path / "new_dir"
    result = plan("--dry-run", "--output", str(out))
    assert result["backend"] == "cpu-world"
    assert result["protocol"] == "real_v399r1_neighbor82_cpu_world"
    assert result["algorithm"] == "matd3"
    assert result["command"][0] == sys.executable
    assert "uav_baselines.run_world" in result["command"]
    assert (ROOT / "baselines/matd3_masac/configs/matd3_vanilla.json").as_posix() in result["command"]
    assert "--world-root" in result["command"]
    assert not out.exists()


def test_masac_selects_masac_vanilla(tmp_path: Path) -> None:
    result = plan("--algo", "masac", "--dry-run", "--output", str(tmp_path / "nascent"))
    assert any(x.endswith("/masac_vanilla.json") for x in result["command"])


def test_smoke_runs_real_world_not_synthetic(tmp_path: Path) -> None:
    result = plan("--smoke", "--dry-run", "--output", str(tmp_path / "new_dir"))
    command = result["command"]
    assert "--steps" in command and command[command.index("--steps") + 1] == "8"
    assert "--num-envs" in command and command[command.index("--num-envs") + 1] == "1"
    assert "--self-test" not in command
    assert "synthetic" not in result["protocol"]


def test_unified_synthetic_self_test_label_and_mode(tmp_path: Path) -> None:
    result = plan(
        "--backend", "fp32-unified", "--algo", "masac",
        "--self-test", "--dry-run", "--output", str(tmp_path / "not_yet"),
    )
    assert result["protocol"] == "synthetic_neighbor82_self_test_NOT_real_world"
    assert "--self-test" in result["command"]
    assert result["command"][result["command"].index("--device") + 1] == "cpu"
    assert "--use-warp-world" not in result["command"]


def test_unified_real_does_not_fall_back_to_synthetic(tmp_path: Path) -> None:
    result = plan(
        "--backend", "fp32-unified", "--algo", "matd3",
        "--q1-preset", "q1_layernorm", "--dry-run",
        "--output", str(tmp_path / "future"),
    )
    cmd = result["command"]
    assert "--use-warp-world" in cmd
    assert "--self-test" not in cmd
    assert cmd[cmd.index("--device") + 1] == "cuda:0"
    assert cmd[cmd.index("--world-device") + 1] == "cpu"
    assert cmd[cmd.index("--q1-preset") + 1] == "q1_layernorm"


def test_forward_underlying_flags_only_after_separator(tmp_path: Path) -> None:
    result = plan(
        "--output", str(tmp_path / "n"), "--dry-run",
        "--", "--steps", "128", "--warmup", "16",
    )
    assert result["command"][-4:] == ["--steps", "128", "--warmup", "16"]


@pytest.mark.parametrize("flags", [
    ("--backend", "cpu-world", "--algo", "flash_masac_dist"),
    ("--backend", "fp32-unified", "--algo", "fast_matd3_simbav2"),
    ("--backend", "fp32-unified", "--algo", "flash_masac_dist"),
    ("--backend", "fp32-unified", "--q1-preset", "v399_stable"),
    ("--backend", "cpu-world", "--self-test"),
    ("--backend", "cpu-world", "--q1-preset", "q1_layernorm"),
    ("--backend", "fp32-unified", "--smoke"),
    ("--seed", "-1"),
    ("--backend", "cpu-world", "--", "--config", "hidden.json"),
    ("--backend", "cpu-world", "--", "--out=/tmp/over"),
    ("--backend", "fp32-unified", "--", "--synthetic-self-test"),
    ("--backend", "fp32-unified", "--", "--checkpoint-dir", "/tmp/other"),
])
def test_invalid_or_misleading_flags_rejected(flags: tuple[str, ...]) -> None:
    proc = cli(*flags)
    assert proc.returncode != 0


def test_output_must_be_outside_git_and_not_overwritten(tmp_path: Path) -> None:
    inside = ROOT / "outputs" / "e2e_should_reject"
    assert cli("--output", str(inside), "--dry-run").returncode == 2
    existing = tmp_path / "already"
    existing.mkdir()
    assert cli("--output", str(existing), "--dry-run").returncode == 2
    assert not inside.exists()


def test_bash_entrypoint_passes_through(tmp_path: Path) -> None:
    proc = subprocess.run(
        ["bash", str(ROOT / "run_e2e.sh"), "--smoke", "--dry-run",
         "--output", str(tmp_path / "planned")],
        cwd=ROOT, text=True, capture_output=True, timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["protocol"] == "real_v399r1_neighbor82_cpu_world"
