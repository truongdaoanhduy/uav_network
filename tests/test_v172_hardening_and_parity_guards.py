"""V172 targeted regression tests for V172-F1 through V172-F4 hardening fixes."""
from __future__ import annotations
import ast
import importlib.util
import subprocess
import sys
from pathlib import Path
import pytest

BASE = Path(__file__).resolve().parents[1]

def _load_mod(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, BASE / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_f1_v151_launch_dry_run_no_mkdir_and_symmetric_mask_and_pins(tmp_path):
    src = (BASE / "scripts/gpu/v151_launch.py").read_text(encoding="utf-8")
    for expected_hash in (
        "6a99bcb8fcccd12b124fc9d3c18c69ac906cd4891de5ded28232dab82b778e6a",  # V147
        "a04e0b97eec589801021ac9147509d8f30f55ed9c7d3a5289ddaa491643f4565",  # V149
        "a763f5e0e122456a0785a468682da682fa3b6e5fcdb5d81b0831ba4bef179458",  # V149_ADAM
        "81a48670d46867367809c05c1fd3396e68ad7e6784bedb4e408f255335b8889c",  # LEARNER_CFG
    ):
        assert expected_hash in src, f"Missing SHA-256 pin {expected_hash} in v151_launch.py"

    target = tmp_path / "dry_run_must_not_create"
    proc = subprocess.run(
        [sys.executable, str(BASE / "scripts/gpu/v151_launch.py"),
         "--algorithm", "both", "--episodes", "2000", "--offline-ok",
         "--no-v149-per-agent-alpha", "--runs-dir", str(target)],
        capture_output=True, text=True, cwd=BASE
    )
    assert proc.returncode == 0, proc.stderr
    assert not target.exists(), "v151_launch.py dry-run must not create runs_dir"
    assert "--v147-inactive-agent-mask" not in proc.stdout, "MATD3 mask must be symmetric with --no-v149-per-agent-alpha"

    proc2 = subprocess.run(
        [sys.executable, str(BASE / "scripts/gpu/v151_launch.py"),
         "--algorithm", "both", "--episodes", "2000", "--offline-ok",
         "--runs-dir", str(target)],
        capture_output=True, text=True, cwd=BASE
    )
    assert proc2.returncode == 0, proc2.stderr
    # Monitor command must receive masking flags for W&B provenance
    assert proc2.stdout.count("--v149-per-agent-alpha") >= 2
    assert proc2.stdout.count("--v147-inactive-agent-mask") >= 2


def test_f2_rollout_wraps_world_guard_in_scoped_stream_and_frees_learner():
    src = (BASE / "scripts/gpu/run_v151_episode_rollout.py").read_text(encoding="utf-8")
    assert "def _guard_world(" in src, "run_v151_episode_rollout.py should guard world.guard() with wp.ScopedStream"
    assert "_guard_world(world" in src
    # Verify learner freed before best_checkpoint reload
    eval_idx = src.index('result["heldout_evaluation"] = evaluate_policy_heldout(')
    save_idx = src.index('learner.save(args.save_checkpoint)')
    between = src[save_idx:eval_idx]
    assert "del learner" in between, "Free training learner before loading best_checkpoint for final held-out eval"


@pytest.mark.parametrize("bad_args", [
    ["--seed", "-1"],
    ["--seed", "2147400000"],
    ["--seed", "44", "--validation-seed", "-5"],
    ["--seed", "44", "--eval-seed", "2147483648"],
])
def test_f3_v151_cli_rejects_int32_seed_overflow_early(bad_args, tmp_path):
    mod = _load_mod("v151_cli_v172", "scripts/gpu/v155_cli/v151.py")
    argv = [
        "--algorithm", "matd3",
        "--scenario", str(BASE / "research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"),
        "--learner-config", str(BASE / "configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml"),
        "--episodes", "1024",
        "--episode-steps", "1000",
        "--output", str(tmp_path / "out.json"),
    ] + bad_args
    old_argv = sys.argv
    try:
        sys.argv = ["run_v151_episode_rollout.py"] + argv
        with pytest.raises(SystemExit):
            mod.parse_and_validate_args(BASE, "v172 seed check")
    finally:
        sys.argv = old_argv


@pytest.mark.parametrize("rel", [
    "scripts/gpu/v163_original_simpy_packet_event_probe.py",
    "scripts/gpu/v163_warp_gpu_packet_event_probe.py",
    "scripts/gpu/v165_capture_ablation_actual_warp_probe.py",
    "scripts/gpu/v165_original_simpy_ttl_nodecount_matrix.py",
])
def test_f4_parity_probes_have_zero_bare_asserts_under_python_O(rel):
    tree = ast.parse((BASE / rel).read_text(encoding="utf-8"))
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert asserts == [], f"{rel} still contains bare assert statements at lines {asserts}"
