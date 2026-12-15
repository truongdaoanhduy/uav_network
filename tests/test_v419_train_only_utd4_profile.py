"""No-Torch contract check for isolated V419 training-only preset."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "scripts" / "v419_train_only_utd4.py"


def _dry_run(*flags):
    p = subprocess.run([sys.executable, str(PRESET), "--dry-run", "--outer-steps", "200", *flags],
                       cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_v419_train_only_fixed_training_contract():
    p = _dry_run()
    cmd = p["command"]
    for flag, expected in (("--num-envs", "1024"), ("--batch-size", "2048"),
                           ("--replay-capacity", "1000000"), ("--utd", "4"), ("--tau", "0.01"),
                           ("--warmup-outer-steps", "4"), ("--horizon", "1000"),
                           ("--obs-dim", "91"), ("--cont-dim", "5"),
                           ("--disc-dim", "8"), ("--eval-envs", "0"),
                           ("--eval-interval", "0"), ("--mode", "single_gpu")):
        assert cmd[cmd.index(flag) + 1] == expected
    assert "--use-warp-world" in cmd and "--synthetic-self-test" not in cmd
    assert "--training-fig10-metrics" in cmd
    assert p['training_fig10_metrics'] is True
    assert p['actor_snapshot_stride_vector_steps']==150
    assert p['training_top20_checkpoints']==20
    assert p['top20_min_completed_episodes_per_window']==8
    assert p['top20_visibility']=='selection_only_not_convergence_plots'
    assert '--training-top20' in cmd
    assert cmd[cmd.index('--top20-min-episodes')+1]=='8'
    assert p['deferred_validation_episodes_per_actor']==100
    assert p['deferred_final_heldout_test_episodes']==1000
    assert p['training_seed']==44
    assert "--save-full-checkpoint" not in cmd
    assert p["allocated_replay_capacity"] == 1_000_448
    assert p["polyak_tau"] == 0.01
    assert p["eval_enabled"] is False and p["test_enabled"] is False


def test_v419_train_only_algorithms_and_checkpoint_modes():
    p = _dry_run("--algo", "masac", "--checkpoint-interval", "1000", "--save-full-checkpoint")
    cmd = p["command"]
    assert cmd[cmd.index("--algo") + 1] == "masac"
    assert cmd[cmd.index("--checkpoint-interval") + 1] == "1000"
    assert "--save-full-checkpoint" in cmd


def test_v419_train_only_rejects_invalid_step_counts():
    for value in ("0", "-1"):
        p = subprocess.run([sys.executable, str(PRESET), "--dry-run", "--outer-steps", value],
                           cwd=ROOT, capture_output=True, text=True)
        assert p.returncode != 0
        assert "must be positive" in p.stderr
