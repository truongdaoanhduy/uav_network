"""V167 targeted regression tests for N001-N006 hardening fixes."""
from __future__ import annotations
import ast
import importlib.util
import math
import sys
from pathlib import Path
import pytest

BASE = Path(__file__).resolve().parents[1]
YAML_V157 = BASE / "research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"

def _ensure_paths():
    for p in (BASE, BASE / "research/zhang_xue/src", BASE / "scripts/gpu"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)

_ensure_paths()
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params


@pytest.mark.parametrize("kwargs", [
    {"max_events": float("nan")},
    {"max_events": True},
    {"max_events": 100.5},
    {"seed": float("nan")},
    {"seed": -1},
    {"seed": "44"},
    {"seed": True},
    {"device": 123},
    {"device": "   "},
    {"envs": True},
    {"envs": 4.5},
    {"horizon": True},
    {"horizon": 100.5},
    {"queue_capacity": True},
    {"queue_capacity": 64.5},
    {"enable_fp_unlatch": "false"},
    {"enable_fp_unlatch": float("nan")},
    {"enable_tp_unlatch": None},
    {"enable_tp_unlatch": 0},
    {"enable_peer": "false"},
    {"enable_data_mule": "false"},
    {"decentralized_peer_select": "false"},
    {"enable_peer": False, "enable_data_mule": True},
    {"v_max_mps": True},
    {"noise_power_w": True},
    {"per_building_loss_db": True},
    {"per_building_loss_db": None},
    {"ds_aoi_eta": None},
    {"dt_s": True},
    {"dt_s": None},
])
def test_n001_v79_v80_params_reject_invalid_types_and_nan(kwargs):
    with pytest.raises(ValueError):
        GPUWorldV80Params.from_yaml(YAML_V157, envs=kwargs.pop("envs", 1),
                                    device=kwargs.pop("device", "cpu"),
                                    seed=kwargs.pop("seed", 44), **kwargs)


def test_n001_frozen_v157_yaml_still_valid():
    p = GPUWorldV80Params.from_yaml(YAML_V157, envs=1, device="cpu", seed=44)
    assert p.envs == 1
    assert p.horizon == 1000
    assert p.enable_tp_unlatch is False
    assert p.strict_braking_terminate is False


def test_n002_heldout_eval_checks_warp_overflow():
    src = (BASE / "scripts/gpu/episode_metrics_v87.py").read_text(encoding="utf-8")
    assert 'world.network.data["overflow"]' in src or "require_no_warp_overflow" in src
    assert "overflow_checked_steps" in src


def test_n003_v157_launch_pins_adam_and_learner_yaml():
    src = (BASE / "scripts/gpu/v157_launch.py").read_text(encoding="utf-8")
    assert "v149_per_coordinate_adam.py" in src
    assert "v145_core_e1024_b2048_cpu_r500k.yaml" in src
    assert "a763f5e0e122456a0785a468682da682fa3b6e5fcdb5d81b0831ba4bef179458" in src
    assert "81a48670d46867367809c05c1fd3396e68ad7e6784bedb4e408f255335b8889c" in src


def test_n003_v151_launch_passes_matd3_inactive_mask():
    src = (BASE / "scripts/gpu/v151_launch.py").read_text(encoding="utf-8")
    assert "--v147-inactive-agent-mask" in src


def test_n004_train_rollout_wraps_world_init_in_scoped_stream():
    src = (BASE / "scripts/gpu/run_v151_episode_rollout.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found_scoped_init = False
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            ctx_src = ast.unparse(node)
            if "ScopedStream" in ctx_src and "WarpParallelMissionV80(params)" in ctx_src:
                found_scoped_init = True
                break
    assert found_scoped_init, "WarpParallelMissionV80(params) in run_v151_episode_rollout.py must be wrapped in wp.ScopedStream"


def test_n005_v151_cli_error_message_not_contradictory():
    src = (BASE / "scripts/gpu/v155_cli/v151.py").read_text(encoding="utf-8")
    assert "--save-validation-snapshots requires --eval-interval > 0" not in src
    assert "--save-validation-snapshots requires --validation-every-episodes > 0" in src


def test_n005_v157_launch_dry_run_has_no_mkdir_side_effect(tmp_path):
    spec = importlib.util.spec_from_file_location("v157_launch_v167", BASE / "scripts/gpu/v157_launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    target = tmp_path / "never_created_on_dry_run"
    old_argv = sys.argv
    try:
        sys.argv = ["v157_launch.py", "--algorithm", "matd3", "--episodes", "2000", "--steps", "1000",
                    "--offline-ok", "--runs-dir", str(target)]
        rc = mod.main()
    finally:
        sys.argv = old_argv
    assert rc == 0
    assert not target.exists(), "Dry-run must not create runs_dir on disk"


def test_n006_train_rollout_frees_world_before_heldout_eval():
    src = (BASE / "scripts/gpu/run_v151_episode_rollout.py").read_text(encoding="utf-8")
    snap_idx = src.index('result["mission_snapshot"] = mission_snapshot(world)')
    eval_idx = src.index('result["heldout_evaluation"] = evaluate_policy_heldout(')
    between = src[snap_idx:eval_idx]
    assert "del world" in between, "Training world should be freed before allocating final held-out world"
