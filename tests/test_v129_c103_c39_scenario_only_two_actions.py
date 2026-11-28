"""V129 scenario-only red/green regression: two learned XY controls and fresh DS success."""
from pathlib import Path
import numpy as np
import pytest
import yaml
from zhang_xue.environment.core import ZhangXue7NodePacketEnv
from zhang_xue.environment.configuration import EnvConfigV54
from zhang_xue.learners.actor_adapter import step_from_policy_action, step_normalized_xy_2d

BASE = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"


def _make(seed=44):
    cfg = EnvConfigV54(**yaml.safe_load(BASE.read_text()))
    assert cfg.belief_inference_mode == "dempster_shafer"
    assert cfg.comm_action_mode == "compact_3"
    assert cfg.enable_tx_power_control is False
    assert cfg.tx_power_w == 0.1
    assert cfg.uav_alt_m == 50.0
    env = ZhangXue7NodePacketEnv(cfg)
    _, _, mask = env.reset(seed=seed)
    return env, mask


class FakeAction:
    def __init__(self, dims):
        self.continuous = np.zeros((6, dims), dtype=np.float32)
        self.destination = np.zeros(6, dtype=np.int64)


def test_c103_fixed_tx_rejects_third_learned_action_without_side_effects():
    env, mask = _make()
    p0, b0, t0 = env.positions.copy(), env.battery_j.copy(), env.t
    with pytest.raises(ValueError, match="C103 action ABI"):
        step_from_policy_action(env, FakeAction(3), mask, power_control="fixed")
    np.testing.assert_array_equal(env.positions, p0)
    np.testing.assert_array_equal(env.battery_j, b0)
    assert env.t == t0


def test_c103_fixed_tx_2d_xy_runs_one_actual_cpu_step():
    env, mask = _make()
    out = step_from_policy_action(env, FakeAction(2), mask, power_control="fixed")
    assert len(out) == 7
    assert env.t == 1
    assert env.cfg.enable_tx_power_control is False
    assert env.net.tx_power_per_radio[0] == pytest.approx(0.1)


def test_c103_wrong_shape_is_rejected_for_learned_power_branch():
    env, mask = _make()
    env.cfg.enable_tx_power_control = True
    with pytest.raises(ValueError, match="C103 action ABI"):
        step_from_policy_action(env, FakeAction(2), mask, power_control="learned")


def test_c39_all_ever_but_only_14_current_ds_no_longer_terminates():
    env, mask = _make()
    tids = np.flatnonzero(env.true_targets)
    assert len(tids) == 15
    g = env.net.gcs_id
    env.gcs_tp_latch[tids] = 1
    env.net.ledger_pos[g, 0, tids] = 2
    env.net.ledger_gen_ts_s[g, 0, tids] = 0
    env.net.ledger_neg[g, 0, tids[0]] = 2
    zero_xy = np.zeros((6, 2), dtype=np.float32)
    silent = np.zeros(6, dtype=np.int32)
    _, _, _, _, terminal, truncated, info = env.step(zero_xy, silent)
    assert info["gcs_tp_confirmed"] == 15
    assert info["gcs_tp_active_confirmed"] == 14
    assert info["mission_success_contract"] == "current_ds_at_gcs"
    assert info["mission_success_ever_confirmed"] is True
    assert info["mission_success_current_ds"] is False
    assert terminal is False and truncated is False
    # Re-establish contemporaneous DS support, without adding any learned action.
    env.net.ledger_neg[g, 0, tids[0]] = 0
    _, _, _, _, terminal, truncated, info = env.step(zero_xy, silent)
    assert info["gcs_tp_active_confirmed"] == 15
    assert info["mission_success_current_ds"] is True
    assert terminal is True and truncated is False


def test_v129_no_third_axis_and_no_new_learning_comm_contract():
    env, mask = _make()
    from zhang_xue.learners.actor_adapter import scale_normalized_xy_to_mps
    v = scale_normalized_xy_to_mps(np.array([[1., 1.]] * 6), v_max_mps=15.0)
    assert v.shape == (6, 2)
    np.testing.assert_allclose(np.linalg.norm(v, axis=-1), 15.0)
    assert mask.shape == (6, 3)
    assert env.positions.shape[0] == 7  # 6 UAVs + the ground antenna / radio
