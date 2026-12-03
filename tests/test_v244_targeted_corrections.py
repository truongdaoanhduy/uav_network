"""V244 corrections: avoid silent PHY corruption and inconsistent spawn clearance."""
import numpy as np
import pytest
from types import SimpleNamespace
from zhang_xue.gpu.runtime_v67 import normalize_phy_inputs
from zhang_xue.environment.core import ZhangXue7NodePacketEnv
from zhang_xue.mobility.flight_safety_energy import trajectory_safety_violations


def test_blackout_three_column_two_rows_is_rejected_not_silently_reshaped():
    positions = np.zeros((1, 7, 3), np.float32)
    with pytest.raises(ValueError, match="per-circle radii"):
        normalize_phy_inputs(positions, [], [[100, 200, 120], [350, 400, 130]], envs=1, radios=7)


def test_valid_blackout_center_pairs_preserved():
    positions = np.zeros((1, 7, 3), np.float32)
    _, _, bo = normalize_phy_inputs(positions, [], [[100, 200], [350, 400]], envs=1, radios=7)
    np.testing.assert_array_equal(bo, [[100, 200], [350, 400]])


def test_spawn_corner_uses_same_conservative_margin_as_safety():
    # Building corner has L2 delta sqrt(1.6^2+1.6^2)>2 but L-inf delta<2.
    env = object.__new__(ZhangXue7NodePacketEnv)
    env.cfg = SimpleNamespace(map_size_m=1000.,dt_s=1.,uav_safe_distance_m=50.)
    env.actor_n = 6
    env.cell_size_m = 50.
    env.buildings = [(63.4, 83.4, 25., -25.)]  # upper corner (88.4,108.4)
    env.positions = np.zeros((7,3), np.float64)
    env.positions[6,:] = [0.,0.,0.]
    env._ensure_safe_spawn(1.0)
    safe = trajectory_safety_violations(env.positions[:6,:2], np.zeros((6,2)), np.ones(6,bool),
        env.buildings,map_size_m=1000.,dt_s=1.,uav_safe_distance_m=50.)
    assert not any(safe.values()),safe
