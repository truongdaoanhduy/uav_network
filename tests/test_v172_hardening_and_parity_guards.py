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
