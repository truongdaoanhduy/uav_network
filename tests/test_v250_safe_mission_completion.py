"""Synthetic whole-tick checks for safety precedence over GCS completion."""
from pathlib import Path

import numpy as np
import pytest

from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.core import ZhangXue7NodePacketEnv


SCENARIO = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs/scenario_v249_energy220k_h1200.yaml"


@pytest.mark.parametrize("case, expected_reason", [("boundary", 1), ("safe", 4), ("empty", 6)])
def test_numpy_cpu_safety_overrides_mission_success_but_not_gcs_fact(case, expected_reason):
    world = ZhangXue7NodePacketEnv(load_scenario(SCENARIO), seed=44)
    world.reset(seed=44)
    truth = world.true_targets
    # Data from a previous legal step may already be in the GCS ledger by
    # the time this transition evaluates motion and publishes TP latches.
    world.net.ledger_gen_ts_s[world.gcs_id, 0, truth] = 0
    world.net.ledger_pos[world.gcs_id, 0, truth] = 3
    if case == "boundary":
        world.positions[0, 0] = 1.0  # deliberately pre-invalid state
    elif case == "empty":
        world.battery_j[:] = 0.0
    _, _, _, reward, terminated, truncated, info = world.step(
        np.zeros((6, 2)), np.zeros(6, np.int32)
    )
    assert bool(terminated) and not bool(truncated)
    assert world.gcs_tp_active[truth].sum() == 30
    assert info["gcs_tp_confirmed"] == 30
    assert info["termination_reason"] == expected_reason
    assert info["mission_success_current_ds"] == (case != "boundary")
    if case == "boundary":
        assert info["mission_success_ever_confirmed"] is False
        assert reward == -world.cfg.safety_failure_penalty
        assert info["r_gcs_tp"] == info["r_gcs_aoi"] == 0.0
    else:
        assert reward > 0
