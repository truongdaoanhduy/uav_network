"""V309 borrowed UavNetSim contract and real Warp queue/PHY/HELLO tests.

The source of truth is the pinned upstream checkout, imported in a subprocess.
CPU and CUDA executions share the SAME Warp code.  This suite only claims the
borrowed primitives, not identity of custom routing / receiver lock.
"""
from __future__ import annotations
from pathlib import Path
import json
import math
import subprocess
import sys
import numpy as np
import pytest
import warp as wp

from scripts.gpu.v309_uavnetsim_borrowed_contract import (
    UPSTREAM_COMMIT, read_pinned_upstream, verify_v309_borrowed_core,
)
from scripts.gpu.run_v309_uavnetsim_borrowed_core import build_command
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67

ROOT = Path(__file__).resolve().parents[1]
YAML = ROOT / "research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml"


def _strict_params():
    return GPUWorldV80Params.from_yaml(
        YAML, envs=1, device="cpu", seed=44,
        scenario_overrides=("enable_peer_dissemination=true", "enable_data_mule_forwarding=true"),
        queue_capacity=200, data_frame_profile="uavnetsim_plus_ds_app",
        cw_inclusive_upper=0, enable_strongest_capture=True,
        overlap_weighted_sinr_optin=True, decouple_wait_ack=True,
        upstream_hello_jitter=True,
    )


def _devices():
    devices = ["cpu"]
    if wp.is_cuda_available():
        devices.append("cuda:0")
    return devices


def _put(net, name, idx, val):
    import torch
    arr = wp.to_torch(net.data[name])
    if isinstance(val, np.ndarray):
        arr[idx] = torch.as_tensor(val, device=arr.device)
    else:
        arr[idx] = val


def test_source_pinning_and_borrowed_core_source_values():
    p = _strict_params()
    result = verify_v309_borrowed_core(ROOT, p)
    assert result["commit"] == UPSTREAM_COMMIT
    assert len(result["watched_sha256"]) >= 7
    assert result["constants"]["queue_cap"] == 200
    assert math.isclose(result["constants"]["noise_power_w"], 4.3895770929315463e-13)
    assert result["constants"]["header_us"] == 232
    assert result["effective"]["data_frame_profile"] == "uavnetsim_plus_ds_app"
    assert result["constants"]["bit_rate"] == 2e6
    assert result["constants"]["ack_timeout_us"] == 180
    assert result["effective"]["hello_jitter"]
    p.queue_capacity = 64
    with pytest.raises(ValueError, match="queue"):
        verify_v309_borrowed_core(ROOT, p)


def test_launcher_isolated_from_historical_v298_and_rejects_overrides():
    cmd = build_command(["--algorithm", "matd3", "--envs", "1",
                         "--steps", "2", "--output", "/tmp/v309_locked.json"])
    assert cmd.count("--v309-uavnetsim-borrowed-core") == 1
    assert cmd.count("--uavnetsim-warp-a2a-v298") == 1
    for bad in ("--scenario-set", "--v307-overlap-weighted-sinr", "--scenario"):
        with pytest.raises(ValueError):
            build_command(["--algorithm", "matd3", bad, "evil"])


def test_upstream_queue_200_is_supported_and_201_rejected():
    n = WarpCompressedRadioNetworkV67(
        1, num_uavs=2, grid_w=2, q_cap=200, device="cpu", seed=44,
        upstream_hello_jitter=True, data_frame_profile="uavnetsim_plus_ds_app",
    )
    assert int(n.dims.q_cap) == 200
    assert n.data["active_slot"].dtype == wp.int16
    assert int(n.dims.data_header_us) == 280
    assert n.data["q_order"].shape[-1] == 200
    with pytest.raises(ValueError, match="q_cap"):
        WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, q_cap=201, device="cpu")
    p = _strict_params()
    p.queue_capacity = 201
    with pytest.raises(ValueError, match="queue_capacity"):
        p.validate()


@pytest.mark.parametrize("device", _devices())
def test_hello_jitter_each_period_has_upstream_range_and_independent_rng(device):
    n = WarpCompressedRadioNetworkV67(
        1, num_uavs=2, grid_w=2, q_cap=4,
        device=device, seed=44, upstream_hello_jitter=True,
    )
    initial = n.data["hello_due"].numpy()[0].astype(np.int64).copy()
    hello_rng_initial = n.data["hello_rng"].numpy()[0].copy()
    n.step(duration_us=25_000, max_events=2000)
    new = n.data["hello_due"].numpy()[0].astype(np.int64)
    delta = new - initial
    assert np.all((delta >= 501000) & (delta <= 502000)), (initial, new)
    assert not int(n.data["overflow"].numpy()[0])
    assert not np.array_equal(hello_rng_initial, n.data["hello_rng"].numpy()[0])
    # One additional periodic schedule (not merely random reset phase).
    n.step(duration_us=505_000, max_events=20000)
    latest = n.data["hello_due"].numpy()[0].astype(np.int64)
    delta2 = latest - new
    assert np.all((delta2 >= 501000) & (delta2 <= 502000)), (new, latest)
    # Replaying the same seed and same simulated time must preserve the exact
    # jitter schedule, even though its values differ from Python Random's sequence.
    other = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, q_cap=4,
                                         device=device, seed=44, upstream_hello_jitter=True)
    other.step(duration_us=530_000, max_events=20000)
    assert np.array_equal(n.data["hello_due"].numpy(), other.data["hello_due"].numpy())
    assert np.array_equal(n.data["hello_rng"].numpy(), other.data["hello_rng"].numpy())


@pytest.mark.parametrize("device", _devices())
def test_queue_full_200_and_highest_slot_199_ack_not_overflow(device):
    n = WarpCompressedRadioNetworkV67(
        1, num_uavs=2, grid_w=2, q_cap=200, k_entries=1,
        device=device, seed=44, enable_peer=False, enable_data_mule=False,
        data_frame_profile="uavnetsim_plus_ds_app",
        overlap_weighted_sinr_optin=True, decouple_wait_ack=True,
        cw_inclusive_upper=0,
    )
    from zhang_xue.gpu.state_v67 import NEVER_US
    _put(n, "hello_due", (0, slice(None)), NEVER_US)
    _put(n, "q_count", (0, 0), 200)
    _put(n, "q_order", (0, 0, slice(None)), np.arange(200, dtype=np.uint8))
    _put(n, "q_used", (0, 0, slice(None)), 1)
    _put(n, "q_type", (0, 0, slice(None)), 0)
    _put(n, "q_src", (0, 0, slice(None)), 0)
    _put(n, "q_dst", (0, 0, slice(None)), 2)  # first 199 packets unroutable
    _put(n, "q_dst", (0, 0, 199), 1)          # only the highest physical slot is routable
    _put(n, "q_pid", (0, 0, slice(None)), np.arange(1, 201, dtype=np.int32))
    _put(n, "q_seq", (0, 0, slice(None)), np.arange(1, 201, dtype=np.int32))
    _put(n, "q_expiry", (0, 0, slice(None)), 10_000_000)
    _put(n, "q_visited", (0, 0, slice(None)), 1)
    _put(n, "route_hop", (0, 0, 1), 1)
    _put(n, "route_expiry", (0, 0, 1), 10_000_000)
    gain = np.zeros((1, 3, 3), dtype=np.float32)
    gain[0, 0, 1] = gain[0, 1, 0] = 1e-7
    n.set_channel_gain(gain)
    n.step(duration_us=5_000, max_events=20000)
    assert int(n.data["overflow"].numpy()[0]) == 0
    assert int(n.data["stats_mac_ack"].numpy()[0]) >= 1
    assert int(n.data["q_count"].numpy()[0, 0]) == 199
    assert int(n.data["q_used"].numpy()[0, 0, 199]) == 0


@pytest.mark.parametrize("device", _devices())
def test_a2a_gain_formula_against_real_upstream_python(device):
    # Match upstream A2A path_gain; geometry selection is a separate model.
    p = np.array([[[0.0, 0.0, 50.0], [300.0, 0.0, 50.0],
                   [0.0, 300.0, 0.0]]], dtype=np.float32)
    buildings = [(150.0, 0.0, 30.0, 110.0)]  # cylinder blocks only UAV0-UAV1
    local = compute_channel_gain_v67_np(
        p, buildings, [], 0, 20, 50.0,
        obstacle_model="uavnetsim_a2a",
    )
    src = ("import json; from phy.a2a import path_gain; "
           "print(json.dumps([path_gain(300,2.4e9,'urban',False),"
           "path_gain((300**2+50**2)**.5,2.4e9,'free_space',True)]))")
    out = subprocess.run([sys.executable, "-c", src],
                         cwd=ROOT / "third_party/UavNetSim",
                         capture_output=True, text=True, check=True)
    blocked, clear = json.loads(out.stdout)
    assert np.isclose(local[0, 0, 1], blocked, rtol=5e-5)
    assert np.isclose(local[0, 0, 2], clear, rtol=5e-5)
    net = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=20, q_cap=4,
                                       device=device, seed=44)
    net.update_phy_from_positions(p, buildings, [], 0, 50.0,
                                  obstacle_model="uavnetsim_a2a")
    gpu = net.data["gain"].numpy()
    assert np.allclose(gpu, local, rtol=5e-5, atol=1e-16)
