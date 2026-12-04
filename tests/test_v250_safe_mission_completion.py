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


@pytest.mark.parametrize("case, expected_reason", [("boundary", 1), ("safe", 4), ("empty", 6)])
def test_warp_safety_overrides_mission_success_but_not_gcs_fact(case, expected_reason):
    wp = pytest.importorskip("warp")
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

    world = WarpParallelMissionV80(
        GPUWorldV80Params.from_yaml(SCENARIO, envs=1, device="cpu", seed=44)
    )
    b, net = world.buffers, world.network.data
    truth = np.flatnonzero(b["truth"].numpy()[0])

    def set_slice(a, idx, value):
        host = a.numpy().copy()
        host[idx] = value
        wp.copy(a, wp.array(host, dtype=a.dtype, device=world.device))

    set_slice(net["ledger_gen"], (0, 6, 0, truth), 0)
    set_slice(net["ledger_pos"], (0, 6, 0, truth), 3)
    if case == "boundary":
        set_slice(b["positions"], (0, 0, 0), 1.0)
        set_slice(b["pos_xy"], (0, 0, 0), 1.0)
    elif case == "empty":
        set_slice(b["battery"], (0, slice(None)), 0.0)
    a = wp.zeros((1, 6, 2), dtype=wp.float32, device=world.device)
    d = wp.zeros((1, 6), dtype=wp.int32, device=world.device)
    world.step(a, d)

    assert b["done"].numpy()[0] == b["terminated"].numpy()[0] == 1
    assert b["truncated"].numpy()[0] == 0
    assert b["gcs_tp_active"].numpy()[0, truth].sum() == 30
    assert b["gcs_tp"].numpy()[0, truth].sum() == 30
    assert b["termination_reason"].numpy()[0] == expected_reason
    reward = b["reward"].numpy()[0]
    if case == "boundary":
        assert b["safety_reason"].numpy()[0] == 1
        assert reward == -world.params.safety_failure_penalty
        components = np.zeros(8, dtype=np.float32)
        components[4] = reward
        np.testing.assert_array_equal(b["reward_components"].numpy()[0], components)
    else:
        assert reward > 0

    # Another call must not change terminal state, reward, or logical clocks.
    before_clock = net["now"].numpy().copy()
    before_step = b["episode_step"].numpy().copy()
    world.step(a, d)
    np.testing.assert_array_equal(net["now"].numpy(), before_clock)
    np.testing.assert_array_equal(b["episode_step"].numpy(), before_step)
    assert b["termination_reason"].numpy()[0] == expected_reason
    assert b["reward"].numpy()[0] == reward
