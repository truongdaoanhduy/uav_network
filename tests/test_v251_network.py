"""V251 independent-CPU radio parity and deterministic MAC reset keys."""
import numpy as np
import pytest
import warp as wp

from zhang_xue.communication import common
from zhang_xue.communication.network import SevenRadioCsmaCaNetwork
from zhang_xue.gpu.kernels.phy_v67 import G0_1M, compute_channel_gain_v67_np
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import UAVNETSIM_NOISE_W


@pytest.mark.parametrize("post_gain,expected", [(1.0, True), (10**(-12/10), False), (0.0, False)])
def test_independent_cpu_hello_uses_each_cross_tick_gain(post_gain, expected):
    net = SevenRadioCsmaCaNetwork(
        num_uavs=2, buildings=[], blackout_centers=[], obs_schema_v2=True,
        tx_power_w=.1, noise_power_w=UAVNETSIM_NOISE_W,
    )
    los = G0_1M / 700**2
    net.hello_next_us = [common.INF_TIME_US] * 3
    net.chan_gain[:] = np.array([[0,0,los], [0,0,0], [los,0,0]])
    net.sim_time_us = 999000
    net._enqueue_hello_dv(0)
    radio = net.radios[0]
    radio.active_pkt, radio.pending_hello = radio.pending_hello, None
    radio.mac_state = common.ST_BACKOFF
    radio.state_end_us = 999900
    assert net.run_until_us(1_000_000)
    assert net.radios[2].rx_locked_tx == 0
    net.chan_gain[0, 2] = net.chan_gain[2, 0] = los * post_gain
    assert net.run_until_us(1_001_000)
    assert (0 in net.routes[2]) is expected


def _mac_key_sequence(device, seed=44):
    net = WarpCompressedRadioNetworkV67(9, num_uavs=6, grid_w=6, device=device, seed=seed)
    net.reset()
    before = net.snapshot(("rng", "hello_due", "episode"))
    mask = np.zeros(9, dtype=np.uint8)
    mask[0] = 1
    net.reset(mask)
    after = net.snapshot(("rng", "hello_due", "episode"))
    return before, after


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_mac_keys_break_known_alias_and_preserve_selective_reset(device):
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    before, after = _mac_key_sequence(device)
    assert before["episode"][8] == 2 and after["episode"][0] == 3
    assert before["rng"][8, 0] != after["rng"][0, 3]
    assert np.unique(after["rng"]).size == after["rng"].size
    np.testing.assert_array_equal(before["rng"][1:], after["rng"][1:])
    np.testing.assert_array_equal(before["hello_due"][1:], after["hello_due"][1:])
    _, repeated = _mac_key_sequence(device)
    np.testing.assert_array_equal(after["rng"], repeated["rng"])
    np.testing.assert_array_equal(after["hello_due"], repeated["hello_due"])
    _, other = _mac_key_sequence(device, seed=45)
    assert np.all(after["rng"] != other["rng"])


def test_direct_warp_radio_accepts_tagged_rooftop_geometry():
    net = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=20, device="cpu")
    p = np.array([[[250, 100, 50], [450, 100, 50], [0, 0, 0]]], np.float32)
    buildings = np.array([[350, 100, 40, -40]], np.float32)
    net.update_phy_from_positions(p, buildings, [], 0, 50., obstacle_model="rooftop_knife_edge")
    ref = compute_channel_gain_v67_np(p, buildings, [], 0, 20, 50., obstacle_model="rooftop_knife_edge")
    np.testing.assert_allclose(net.data["gain"].numpy(), ref, rtol=1e-5)
    with pytest.raises(ValueError, match="rectang"):
        net.update_phy_from_positions(p, [[350, 100, 40, 75]], [], 0, 50., obstacle_model="rooftop_knife_edge")
