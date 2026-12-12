"""V266: altitude-only change from frozen V254, with 50m nadir FoV geometry."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

CONFIGS = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs"
OLD = CONFIGS / "scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml"
NEW = CONFIGS / "scenario_v266_energy220k_h1200_h50_r50_b20_t40_rooftop.yaml"


def test_v266_changes_only_altitude_and_matches_90deg_nadir_cone():
    old = vars(load_scenario(OLD))
    new = vars(load_scenario(NEW))
    assert {k for k in old if old[k] != new[k]} == {"uav_alt_m"}
    assert (old["uav_alt_m"], new["uav_alt_m"], new["fov_radius_m"]) == (100.0, 50.0, 50.0)
    assert math.isclose(new["fov_radius_m"], new["uav_alt_m"] * math.tan(math.radians(45.0)), abs_tol=1e-9)
    assert (new["pd"], new["pf"], new["rect_building_height_m"]) == (0.9, 0.1, 110.0)


def test_v266_real_warp_cpu_resets_uav_to_50m():
    w = WarpParallelMissionV80(GPUWorldV80Params.from_yaml(NEW, envs=8, device="cpu", seed=44))
    assert w.params.uav_alt_m == 50.0
    np.testing.assert_allclose(w.buffers["positions"].numpy()[:, :6, 2], 50.0)
    assert (w.buffers["truth"].numpy().sum(axis=1) == 40).all()
    assert not w.buffers["geometry_error"].numpy().any()
    assert np.isfinite(w.buffers["obs"].numpy()).all()


def test_v266_gpu_fov_unsupported_override_is_explicitly_rejected():
    modified = load_scenario(NEW, ("fov_radius_m=100.0",))
    with pytest.raises(ValueError, match="fov_radius_m=100.0"):
        GPUWorldV80Params.from_scenario(modified, envs=1, device="cpu")


def test_v266_distinct_launchers_keep_old_experiments_immutable():
    import os, shlex, subprocess
    root = Path(__file__).resolve().parents[1]
    old_dir = root / 'scripts/experiments/v255_matd3_actor_hidden_bn'
    new_dir = root / 'scripts/experiments/v266_alt50_fov50'
    for name in ('train_20k.sh', 'reproduce.sh'):
        assert 'scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml' in (old_dir/name).read_text()
        assert NEW.name in (new_dir/name).read_text()
    result = subprocess.run(['bash', str(new_dir/'train_20k.sh'), str(root/'outputs/v266_test_dry')],
                            cwd=root, env={**os.environ, 'V266_DRY_RUN':'1','V266_SEEDS':'44'},
                            capture_output=True, text=True, check=True)
    args=shlex.split(result.stdout)
    assert args[args.index('--scenario')+1].endswith(NEW.name)
    assert args[args.index('--target-episodes')+1]=='20000'
    assert args[args.index('--replay-capacity')+1]=='524288'
    assert args[args.index('--updates-per-step')+1]=='4'
    assert args[args.index('--seed')+1]=='44'
