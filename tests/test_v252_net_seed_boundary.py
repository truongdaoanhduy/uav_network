"""V252 checks across MAC run seeds and exact channel-window boundaries."""
import itertools

import numpy as np
import pytest
import warp as wp

from zhang_xue.communication import common
from zhang_xue.communication.network import SevenRadioCsmaCaNetwork
from zhang_xue.gpu.kernels.phy_v67 import G0_1M
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US, ST_BACKOFF, ST_IDLE, UAVNETSIM_NOISE_W


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_mac_seed_domains_do_not_permute_and_share_radio_streams(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")

    def sample(seed):
        net = WarpCompressedRadioNetworkV67(9, num_uavs=6, grid_w=6, device=device, seed=seed)
        before = net.snapshot(("rng", "hello_due"))
        net.reset()
        after = net.snapshot(("rng", "hello_due"))
        keys = np.concatenate((before["rng"].ravel(), after["rng"].ravel()))
        assert np.unique(keys).size == keys.size
        return keys, before["hello_due"]

    seeds = [44, 45, 46, 47, 10044, 10045]
    streams = {seed: sample(seed) for seed in seeds}
    for a, b in itertools.combinations(seeds, 2):
        assert not np.intersect1d(streams[a][0], streams[b][0]).size, (a, b)
    for expected, actual in zip(streams[44], sample(44)):
        np.testing.assert_array_equal(expected, actual)


def _schedule_cpu_hello(start_us, gain):
    net = SevenRadioCsmaCaNetwork(
        num_uavs=2, buildings=[], blackout_centers=[], obs_schema_v2=True,
        tx_power_w=0.1, noise_power_w=UAVNETSIM_NOISE_W,
    )
    net.hello_next_us = [common.INF_TIME_US] * 3
    net.chan_gain[:] = gain
    net.sim_time_us = 999_000
    net._enqueue_hello_dv(0)
    radio = net.radios[0]
    radio.active_pkt, radio.pending_hello = radio.pending_hello, None
    radio.mac_state, radio.state_end_us = common.ST_BACKOFF, start_us
    return net


def _schedule_warp_hello(start_us, gain):
    net = WarpCompressedRadioNetworkV67(
        1, num_uavs=2, grid_w=2, device="cpu", seed=44, enable_peer_telemetry=True,
    )
    net.set_channel_gain(gain[None])

    def put(name, values):
        array = net.data[name]
        wp.copy(array, wp.array(np.asarray(values), dtype=array.dtype, device="cpu"))

    put("hello_due", [[NEVER_US] * 3])
    put("hello_pending", [[1, 0, 0]])
    put("state", [[ST_BACKOFF, ST_IDLE, ST_IDLE]])
    put("deadline", [[start_us, NEVER_US, NEVER_US]])
    return net


@pytest.mark.parametrize("finish_offset_us", [-1, 0, 1])
@pytest.mark.parametrize("fade", [False, True])
def test_cpu_and_warp_finish_hello_in_same_deadline_window(finish_offset_us, fade):
    boundary_us, duration_us = 1_000_000, 440
    start = boundary_us + finish_offset_us - duration_us
    los = G0_1M / 700**2
    gain = np.array([[0, 0, los], [0, 0, 0], [los, 0, 0]], np.float32)
    cpu = _schedule_cpu_hello(start, gain)
    warp = _schedule_warp_hello(start, gain)

    def decoded():
        return 0 in cpu.routes[2], int(warp.data["route_hop"].numpy()[0, 2, 0]) == 0

    assert cpu.run_until_us(boundary_us)
    warp.step(duration_us=boundary_us)
    expected_first = finish_offset_us <= 0
    assert decoded() == (expected_first, expected_first)
    if fade:
        cpu.chan_gain.fill(0)
        warp.set_channel_gain(np.zeros_like(gain[None]))
    assert cpu.run_until_us(boundary_us + 1000)
    warp.step(duration_us=1000)
    expected_final = expected_first or not fade
    assert decoded() == (expected_final, expected_final)


def test_cpu_network_event_budget_can_finish_exactly_at_deadline():
    los = G0_1M / 700**2
    gain = np.array([[0, 0, los], [0, 0, 0], [los, 0, 0]], np.float32)
    cpu = _schedule_cpu_hello(999_560, gain)
    # Start and finish are the only two events; the last one is at target_us.
    assert cpu.run_until_us(1_000_000, max_events=2)
    assert 0 in cpu.routes[2]
    assert cpu.stats["events_processed"] == 2
    # A smaller cap must refuse to process the finish, not silently skip it.
    limited = _schedule_cpu_hello(999_560, gain)
    assert not limited.run_until_us(1_000_000, max_events=1)
    assert limited.sim_time_us == 999_560
    assert not limited.routes[2]


def test_standalone_radio_reset_rejects_malformed_masks_before_mutating():
    net = WarpCompressedRadioNetworkV67(3, num_uavs=2, grid_w=2, device="cpu", seed=44)
    episode = net.data["episode"].numpy().copy()
    for mask in ([2, 0, 0], [.9, 0, 0], [-1, 0, 0], [256, 0, 0], [1, 0]):
        with pytest.raises(ValueError, match="mask"):
            net.reset(mask)
        np.testing.assert_array_equal(net.data["episode"].numpy(), episode)
    net.reset([False, True, False])
    np.testing.assert_array_equal(net.data["episode"].numpy(), episode + [0, 1, 0])
