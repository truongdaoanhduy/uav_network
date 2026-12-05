"""Active V255 20k-episode launcher must preserve V254 and MATD3 actor."""
from pathlib import Path
import os
import shlex
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
LONG = ROOT / "scripts/experiments/v255_matd3_actor_hidden_bn/train_20k.sh"
SMOKE = ROOT / "scripts/experiments/v255_matd3_actor_hidden_bn/reproduce.sh"
SCENE = "research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml"
LEARNER = "configs/learners/v85_canonical_matd3_masac_baseline.yaml"


def command(tmp_path, seed="44"):
    run = subprocess.run(
        ["bash", str(LONG), str(tmp_path)],
        cwd=ROOT, text=True, capture_output=True, check=True, timeout=10,
        env={**os.environ, "V255_DRY_RUN": "1", "V255_SEEDS": seed},
    )
    return shlex.split(run.stdout.strip())


def test_long_run_keeps_exact_v254_scene_and_v255_actor(tmp_path):
    args = command(tmp_path)
    for flags in (
        ("--algorithm", "matd3"), ("--scenario", SCENE),
        ("--learner-config", LEARNER), ("--baseline-mode", "canonical_continuous"),
        ("--replay-action-mode", "raw"), ("--envs", "1024"),
        ("--batch-size", "2048"), ("--steps", "24000"), ("--target-episodes", "20000"), ("--horizon", "1200"),
        ("--learning-starts", "131072"), ("--updates-per-step", "4"),
        ("--replay-capacity", "524288"), ("--replay-backend", "cuda_compact_fp32"), ("--log-interval", "100"),
        ("--eval-interval", "2000"), ("--validation-episodes", "4"),
        ("--eval-episodes", "4"), ("--seed", "44"),
    ):
        assert args[args.index(flags[0])+1] == flags[1]
    for flag in (
        "--matd3-actor-hidden-bn", "--allow-experimental-physics",
        "--save-validation-snapshots",
    ):
        assert flag in args
    for unsafe in ("--resume", "--checkpoint-interval", "--matd3-actor-bn"):
        assert unsafe not in args
    assert args[args.index("--validation-seed")+1] == "20044"
    assert args[args.index("--eval-seed")+1] == "10044"
    assert args[args.index("--world-device")+1]=="cuda:0"
    assert args[args.index("--learner-device")+1]=="cuda:1"
    assert args[args.index("--output")+1].endswith(".json")
    assert "20000" not in SMOKE.read_text()
    assert "--steps 160" in SMOKE.read_text()


def test_long_run_allows_second_seed_without_changed_environment(tmp_path):
    args = command(tmp_path, seed="45")
    assert args[args.index("--seed")+1] == "45"
    assert args[args.index("--validation-seed")+1] == "20045"
    assert args[args.index("--eval-seed")+1] == "10045"
    assert SCENE in args
    assert args[args.index("--output")+1].endswith("s45_rooftop.json")


@pytest.mark.parametrize("bad", ["0", "46", "$(touch /tmp/wrong_seed)", "44,45"])
def test_long_run_rejects_unsupported_seeds(tmp_path, bad):
    p = subprocess.run(
        ["bash", str(LONG), str(tmp_path)],
        cwd=ROOT, text=True, capture_output=True,
        env={**os.environ, "V255_DRY_RUN": "1", "V255_SEEDS": bad}, timeout=10,
    )
    assert p.returncode == 2 and "Unsupported seed" in p.stderr


def test_long_run_model_only_snapshot_warning_not_full_resume():
    text = LONG.read_text()
    assert "full-state BN resume is NOT supported" in text
    assert "--save-validation-snapshots" in text
    assert "--checkpoint-interval" not in text
