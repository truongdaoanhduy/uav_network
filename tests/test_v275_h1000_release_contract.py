"""V275: H1000 active scenario and launchers, without changing V267 historical artifacts."""
from __future__ import annotations
import math
import os
from pathlib import Path
import shlex
import subprocess

import pytest
import yaml

from zhang_xue.configuration.loader import load_scenario
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.mobility.rotary_energy import zeng_propulsion_power_w

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml"
NEW = ROOT / "research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml"
SCRIPTS = ROOT / "scripts/experiments/v275_horizon1000"


def test_only_yml_horizon_changes_and_legacy_remains_1200():
    old = yaml.safe_load(OLD.read_text())
    new = yaml.safe_load(NEW.read_text())
    assert old["safety_horizon_s"] == 1200
    assert new["safety_horizon_s"] == 1000
    assert {k: v for k, v in new.items() if k != "safety_horizon_s"} == {
        k: v for k, v in old.items() if k != "safety_horizon_s"
    }
    cfg = load_scenario(NEW)
    assert cfg.safety_horizon_s == 1000
    assert (cfg.num_uavs, cfg.num_targets, cfg.num_buildings, cfg.num_blackouts) == (6, 40, 20, 7)
    assert (cfg.uav_alt_m, cfg.rect_building_height_m, cfg.fov_radius_m) == (50., 110., 50.)
    assert (cfg.rf_obstacle_model, cfg.ds_fusion_mode, cfg.ds_aoi_eta) == ("rooftop_knife_edge", "sum", 0.)
    p = GPUWorldV80Params.from_scenario(cfg, envs=1024, device="cpu", seed=44)
    assert p.horizon == 1000 and p.queue_capacity == 64
    assert p.static_raw_count and not p.enable_peer and not p.enable_data_mule


@pytest.mark.parametrize("algorithm", ["matd3", "masac"])
def test_20k_launcher_dryrun_preserves_model_and_fp32_config(algorithm, tmp_path):
    script = SCRIPTS / f"train_{algorithm}_20k.sh"
    env = {**os.environ, "V275_DRY_RUN": "1", "V275_SEEDS": "44",
           "V275_WORLD_DEVICE": "cuda:0", "V275_LEARNER_DEVICE": "cuda:1"}
    p = subprocess.run(["bash", str(script), str(tmp_path)], cwd=ROOT, env=env,
                       capture_output=True, text=True, check=True)
    a = shlex.split(p.stdout)
    expected = {
        "--algorithm": algorithm, "--scenario": str(NEW.relative_to(ROOT)),
        "--baseline-mode": "canonical_continuous", "--replay-action-mode": "raw",
        "--seed": "44", "--envs": "1024", "--steps": "20000",
        "--target-episodes": "20000", "--horizon": "1000", "--batch-size": "2048",
        "--learning-starts": "131072", "--updates-per-step": "4",
        "--replay-capacity": "524288", "--replay-backend": "cuda_compact_fp32",
        "--world-device": "cuda:0", "--learner-device": "cuda:1",
    }
    for flag, val in expected.items():
        assert flag in a and a[a.index(flag) + 1] == val, (flag, val, a)
    assert ("--matd3-actor-hidden-bn" in a) == (algorithm == "matd3")
    assert "--allow-experimental-physics" in a
    assert 20000 * 1024 >= 20000 * 1000


def test_h1000_hover_energy_capacity_without_claiming_all_actions_complete():
    c = load_scenario(NEW)
    idle_j = zeng_propulsion_power_w(0) + 15
    assert idle_j * 1000 < c.e_max_j
    assert idle_j * 1200 > c.e_max_j
    assert math.isclose(idle_j, 183.49, abs_tol=0.01)


def test_horizon_runtime_truncation_at_step_1000_on_cpu():
    """One world with hover/constant action, non-learning integration test."""
    import numpy as np
    import warp as wp
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80
    p = GPUWorldV80Params.from_yaml(NEW, envs=1, device="cpu", seed=44)
    w = WarpParallelMissionV80(p)
    continuous = wp.zeros((1, 6, 2), dtype=wp.float32, device="cpu")
    discrete = wp.array(np.ones((1, 6), np.int32), dtype=wp.int32, device="cpu")
    for t in range(1000):
        w.step(continuous, discrete)
        if t in (0, 998):
            assert int(w.buffers["done"].numpy()[0]) == 0
            assert int(w.buffers["failed"].numpy()[0]) == 0
    assert int(w.buffers["done"].numpy()[0]) == 1
    assert int(w.buffers["truncated"].numpy()[0]) == 1
    assert int(w.buffers["terminated"].numpy()[0]) == 0
    assert int(w.buffers["termination_reason"].numpy()[0]) == 8
    assert (w.buffers["battery"].numpy() > 0).all()
    w.auto_reset_gpu()
    assert int(w.buffers["done"].numpy()[0]) == 0
    assert int(w.buffers["episode_step"].numpy()[0]) == 0
