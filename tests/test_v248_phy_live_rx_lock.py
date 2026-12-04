"""V248: a lost-power sender cannot permanently own a live receiver's MAC lock."""
from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US, ST_BACKOFF, ST_IDLE, ST_TX


def put(net, name, values):
    array = net.data[name]
    wp.copy(array, wp.array(np.asarray(values), dtype=array.dtype, device=net.device))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("drain_sender", [True, False])
def test_cross_window_hello_rx_lock_is_released_only_when_sender_dies(device, drain_sender):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    net = WarpCompressedRadioNetworkV67(
        1, num_uavs=2, grid_w=2, device=device, seed=44, enable_peer_telemetry=True,
    )
    gain = np.array([[[0., 0., 1e-4], [0., 0., 1e-4], [1e-4, 1e-4, 0.]]], dtype=np.float32)
    net.set_channel_gain(gain)
    put(net, "hello_due", [[NEVER_US] * 3])
    put(net, "hello_pending", [[1, 1, 0]])
    put(net, "state", [[ST_BACKOFF, ST_BACKOFF, ST_IDLE]])
    put(net, "deadline", [[999_900, 1_000_100, NEVER_US]])
    net.step(duration_us=1_000_000)
    s = net.snapshot(("now", "deadline", "state", "rx_lock", "route_hop"))
    assert s["now"][0] == 1_000_000
    assert s["state"][0, 0] == ST_TX
    assert s["deadline"][0, 0] == 1_000_340
    assert s["rx_lock"][0, 2] == 0
    assert s["route_hop"][0, 2, :2].tolist() == [-1, -1]

    # _move_v80_open flips radio_alive when propulsion battery reaches zero;
    # _update_phy then zeroes both links involving the disabled transmitter.
    if drain_sender:
        net.set_radio_alive(np.array([[0, 1, 1]], dtype=np.uint8))
        gain[:, 0, :] = 0
        gain[:, :, 0] = 0
        net.set_channel_gain(gain)
    net.step(duration_us=1_000)
    s = net.snapshot(("now", "rx_lock", "route_hop", "overflow", "tx_airtime"))
    assert s["now"][0] == 1_001_000
    assert s["overflow"][0] == 0
    assert s["tx_airtime"][0, 1] == 440
    if drain_sender:
        assert s["tx_airtime"][0, 0] == 0  # discarded frame does not later finish
        assert s["route_hop"][0, 2, :2].tolist() == [-1, 1], s
    else:
        # With two strong overlapping HELLOs and default no capture, neither
        # is decoded; an ordinary active lock is NOT removed across the window.
        assert s["route_hop"][0, 2, :2].tolist() == [-1, -1], s
    assert s["rx_lock"][0, 2] == -1
