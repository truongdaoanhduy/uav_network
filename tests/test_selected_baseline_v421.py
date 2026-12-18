"""Verify selection is explicit and experimental settings cannot leak into it."""
from dataclasses import asdict
import json
import subprocess
import sys

import pytest
import yaml

from scripts.presets.selected_v421 import (
    ROOT, DEFAULT_CONFIG, SelectedBaseline, parser, make_command, validate_bank,
)
from scripts.v419_train_only_utd4 import build_parser, make_command as train_command


@pytest.mark.parametrize("algo", ["matd3", "masac"])
def test_selected_train_reaches_existing_production_preset_with_penalty_off(algo):
    cfg = SelectedBaseline.load(DEFAULT_CONFIG)
    args = parser().parse_args(["train", "--algo", algo, "--outer-steps", "2000",
                               "--checkpoint-dir", "/tmp/selected-run"])
    command = make_command(args, cfg)
    inner = build_parser().parse_args(command[2:])
    actual = train_command(inner)
    for flag, expected in [("--contact-rule", "v421_closed"), ("--num-envs", "1024"),
                           ("--batch-size", "2048"), ("--utd", "4"),
                           ("--tau", "0.01"), ("--boundary-capacity", "0")]:
        assert actual[actual.index(flag) + 1] == expected
    assert inner.pre_tanh_reg == 0
    assert "--pre-tanh-reg" not in actual


@pytest.mark.parametrize("key,value", [
    ("pre_tanh_reg", 0.001), ("pre_tanh_reduction", "team_mean"),
    ("contact_rule", "v420"), ("hidden_norm", "batchnorm"),
    ("reward_normalization", True), ("reward_debit_refund", True),
    ("validation_episodes", 150), ("train_seed", True),
    ("actor_layout", "native1000"), ("test_episodes", 100),
])
def test_selected_config_rejects_unapproved_changes(tmp_path, key, value):
    data = asdict(SelectedBaseline()); data[key] = value
    path = tmp_path / "changed.yaml"; path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        SelectedBaseline.load(path)


def test_selected_eval_preserves_seed_protocol_and_exact_budget():
    cfg = SelectedBaseline.load(DEFAULT_CONFIG)
    args = parser().parse_args(["evaluate", "--algo", "masac", "--bank-dir", "/tmp/bank",
                               "--output-dir", "/tmp/eval"])
    cmd = make_command(args, cfg)
    for flag, value in [("--validation-episodes", "100"), ("--test-episodes", "1000"),
                        ("--eval-backend", "pool4000"), ("--eval-batch-envs", "100"),
                        ("--seed-protocol", cfg.seed_protocol)]:
        assert cmd[cmd.index(flag) + 1] == value
    assert "train_only" not in cmd[1]


@pytest.mark.parametrize("change", [{"contact_rule": "v420"}, {"pre_tanh_reg": 0.001},
                                   {"algo": "masac"}, {"pre_tanh_reg": None}])
def test_eval_refuses_wrong_bank_before_dispatch(tmp_path, change):
    bank = dict(algo="matd3", seed=44, contact_rule="v421_closed", pre_tanh_reg=0.)
    bank.update(change); (tmp_path / "manifest.json").write_text(json.dumps(bank))
    args = parser().parse_args(["evaluate", "--algo", "matd3", "--bank-dir", str(tmp_path),
                               "--output-dir", str(tmp_path / "eval")])
    with pytest.raises(ValueError):
        validate_bank(args, SelectedBaseline())


def test_cli_dry_run_does_not_create_run_directory(tmp_path):
    out = tmp_path / "must-not-exist"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/run_selected_baseline.py"),
                             "train", "--algo", "matd3", "--outer-steps", "10",
                             "--checkpoint-dir", str(out), "--dry-run"],
                            text=True, capture_output=True, check=True)
    plan = json.loads(result.stdout)
    assert plan["status"] == "PLAN_ONLY"
    assert plan["baseline"]["pre_tanh_reduction"] == "agent_mean"
    assert not out.exists()
