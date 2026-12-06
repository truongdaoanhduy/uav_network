"""V298 optional UavNetSim-v1 A2A GPU backend contract and original-source parity.

An original upstream checkout is REQUIRED for this parity test; no mock oracle.
Set UAVNETSIM_UPSTREAM_SOURCE to pinned c2703f24... original source directory.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params

ROOT = Path(__file__).resolve().parents[1]
PIN = "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
YAML = ROOT / "research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml"


@pytest.mark.parametrize("cw,capture,valid", [
    (1, False, False), (0, False, False), (1, True, False), (0, True, True),
])
def test_backend_requires_explicit_upstream_mac_contract(cw, capture, valid):
    p = GPUWorldV80Params(obstacle_model="uavnetsim_a2a",
                          cw_inclusive_upper=cw, enable_strongest_capture=capture)
    if valid:
        p.validate()
    else:
        with pytest.raises(ValueError, match="upstream CW"):
            p.validate()


def test_frozen_default_not_changed_and_optin_yaml_is_different():
    a = GPUWorldV80Params()
    assert a.obstacle_model == "multi_obstacle"
    assert a.cw_inclusive_upper == 1
    assert a.enable_strongest_capture is False
    p = GPUWorldV80Params.from_yaml(
        YAML, envs=2, device="cpu", seed=44,
        cw_inclusive_upper=0, enable_strongest_capture=True,
    )
    assert p.obstacle_model == "uavnetsim_a2a"
    assert p.queue_capacity == 64
    assert p.cw_inclusive_upper == 0
    assert p.enable_strongest_capture is True
    assert p.num_targets == 15 and p.num_buildings == 10


def test_cw_rejects_bool_and_non_binary():
    for value in (True, False, -1, 2, 0.0, 1.0):
        p = GPUWorldV80Params(cw_inclusive_upper=value)
        with pytest.raises(ValueError, match="cw_inclusive_upper"):
            p.validate()


@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("distance", [2.0, 10.0, 80.0, 500.0, 1000.0])
def test_a2a_gain_matches_original_uavnetsim_path_gain(blocked, distance):
    path = os.environ.get("UAVNETSIM_UPSTREAM_SOURCE")
    if not path:
        pytest.fail("Original UavNetSim source required: set UAVNETSIM_UPSTREAM_SOURCE")
    upstream = Path(path)
    got_sha = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    assert got_sha == PIN
    if blocked and distance <= 10.0:
        # Keep source, receiver and obstacle physically separated at short range.
        x0, x1 = -distance / 2, distance / 2
        building = (0.0, 0.0, distance / 10, -2.0, 110.0)
    else:
        x0, x1 = 0.0, distance
        building = (distance / 2, 0.0, min(8.0, distance / 10), -2.0, 110.0)
    pos = np.array([[[x0, 0, 50], [x1, 0, 50]]], dtype=np.float32)
    if not blocked:
        buildings = []
    else:
        buildings = [building]
    got = compute_channel_gain_v67_np(
        pos, buildings, [], 0, grid_w=20, cell_size_m=50.0,
        obstacle_model="uavnetsim_a2a",
    )
    code = (
        "import json,sys;sys.path.insert(0,sys.argv[1]);"
        "from phy.a2a import path_gain;"
        "from utils.config import CARRIER_FREQUENCY;"
        "print(json.dumps(path_gain(float(sys.argv[2]),CARRIER_FREQUENCY,"
        "'urban' if sys.argv[3]=='1' else 'free_space',sys.argv[3]=='0')))"
    )
    expected = float(subprocess.check_output(
        [sys.executable, "-c", code, str(upstream), str(distance),
         "1" if blocked else "0"], text=True).strip())
    assert float(got[0, 0, 1]) == pytest.approx(expected, rel=2e-5)
    assert got[0, 1, 0] == got[0, 0, 1]


def test_no_upstream_false_blackout_when_no_blackout_and_physics_is_symmetric():
    pos = np.array([[[0, 0, 50], [75, 0, 50], [0, 150, 50]]], dtype=np.float32)
    g = compute_channel_gain_v67_np(pos, [], [], 0, 20, 50.,
                                     obstacle_model="uavnetsim_a2a")
    assert np.all(g[0] >= 0)
    np.testing.assert_array_equal(g, g.transpose(0, 2, 1))
    assert np.all(np.diag(g[0]) == 0)
