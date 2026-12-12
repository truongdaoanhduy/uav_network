"""V240 final geometry's validation must match the actual spawn kernel."""
from dataclasses import replace
from pathlib import Path

import pytest

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "research/zhang_xue/configs/scenario_v242_energy220k_candidate.yaml"
LEGACY = ROOT / "research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"


@pytest.mark.parametrize("update", [
    {"uav_initialization_id": 0},
    {"uav_initialization_id": 0, "uav_safe_distance_m": 75.0},
])
def test_v240_rejects_fixed_launch_override_before_allocating_gpu_state(update):
    p = GPUWorldV80Params.from_yaml(FINAL, envs=1, device="cpu", seed=44)
    with pytest.raises(ValueError, match="V240/V293 invalid geometry"):
        WarpParallelMissionV80(replace(p, **update))


def test_v240_pinned_and_legacy_initialization_still_validate():
    final = GPUWorldV80Params.from_yaml(FINAL, envs=1, device="cpu", seed=44)
    final.validate()
    assert final.uav_initialization_id == 1
    legacy = GPUWorldV80Params.from_yaml(LEGACY, envs=1, device="cpu", seed=44)
    legacy.validate()
    assert legacy.uav_initialization_id == 0
