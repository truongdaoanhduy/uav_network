"""Pinned UavNetSim wait_idle_channel polls busy entry every SLOT_DURATION."""
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67, SimDimsV67, NEVER_US, ST_IDLE, ST_TX, ST_DIFS, ST_BACKOFF)
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.event_queue_v383 import _arm_idle_v67
from zhang_xue.gpu.kernels.events_v67 import _prepare_starts_v93
from zhang_xue.gpu.kernels.event_phases_v395 import (
    _barrier2_listen_polls_v395, _barrier5_start_tx_v395)


@wp.kernel
def arm(s: NetworkBuffersV67, d: SimDimsV67, t: int):
    _arm_idle_v67(s, d, 0, 0, t, .1, 1.e-11)


@wp.kernel
def poll_and_arm(s: NetworkBuffersV67, d: SimDimsV67, t: int):
    _barrier2_listen_polls_v395(s, d, 0, t, .1, 1.e-11)
    _arm_idle_v67(s, d, 0, 0, t, .1, 1.e-11)


@wp.kernel
def expired_busy_backoff(s: NetworkBuffersV67, d: SimDimsV67, t: int):
    _barrier5_start_tx_v395(s, d, 0, t, .1, 1.e-11, 4.39e-13, 1., wp.uint32(0))


@wp.kernel
def finish_difs(s: NetworkBuffersV67, d: SimDimsV67, t: int):
    _prepare_starts_v93(s, d, 0, t, .1, 1.e-11)


def setval(n, key, idx, val):
    a = n.data[key].numpy().copy()
    a[idx] = val
    n.data[key].assign(a)


def network(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('requires Vast GPU')
    n = WarpCompressedRadioNetworkV67(1, num_uavs=1, grid_w=2,
        device=device, q_cap=16, routing_profile='neighbor82',
        neighbor82_v377=True, enable_peer_telemetry=True)
    n.data['now'].fill_(1_000_000)
    n.data['source_listen_poll_due'].fill_(NEVER_US)
    n.data['hello_due'].fill_(NEVER_US)
    n.data['radio_in_blackout_v396'].zero_()
    setval(n, 'hello_pending', (0, 0), 1)
    setval(n, 'state', (0, 1), ST_TX)
    setval(n, 'gain', (0, 1, 0), 1.e-3)
    setval(n, 'dsdv_feed_poll_phase', (0, 0), 0)
    return n


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_busy_admission_waits_on_source_poll_grid_after_channel_frees(device):
    n = network(device)
    t = 1_000_000
    rng = n.data['rng'].numpy().copy()
    wp.launch(arm, 1, [n.state, n.dims, t], device=device)
    # feed_packet's next 10us admission; then busy polling every 20us.
    assert int(n.data['source_listen_poll_due'].numpy()[0, n.dims.n_radio]) == t + 10
    wp.launch(poll_and_arm, 1, [n.state, n.dims, t + 10], device=device)
    assert int(n.data['source_listen_poll_due'].numpy()[0, n.dims.n_radio]) == t + 30
    setval(n, 'state', (0, 1), ST_IDLE)  # channel frees at 17us
    wp.launch(arm, 1, [n.state, n.dims, t + 17], device=device)
    assert int(n.data['state'].numpy()[0, 0]) == ST_IDLE
    wp.launch(poll_and_arm, 1, [n.state, n.dims, t + 30], device=device)
    assert int(n.data['state'].numpy()[0, 0]) == ST_DIFS
    assert int(n.data['deadline'].numpy()[0, 0]) == t + 30 + n.dims.difs_us
    np.testing.assert_array_equal(n.data['rng'].numpy(), rng)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_busy_backoff_at_zero_preserves_same_owner_without_redraw(device):
    n = network(device)
    t = 1_000_000
    setval(n, 'state', (0, 0), ST_BACKOFF)
    setval(n, 'deadline', (0, 0), t)
    setval(n, 'backoff_rem', (0, n.dims.n_radio), -1)
    wp.launch(expired_busy_backoff, 1, [n.state, n.dims, t], device=device)
    assert int(n.data['state'].numpy()[0, 0]) == ST_IDLE
    assert int(n.data['frozen'].numpy()[0, 0]) == 1
    assert int(n.data['backoff_rem'].numpy()[0, 0]) == 0
    assert int(n.data['backoff_rem'].numpy()[0, n.dims.n_radio]) == -1
    assert int(n.data['source_listen_poll_due'].numpy()[0, n.dims.n_radio]) == t + n.dims.slot_us
    before = n.data['rng'].numpy().copy()
    setval(n, 'state', (0, 1), ST_IDLE)
    resume = t + n.dims.slot_us
    wp.launch(poll_and_arm, 1, [n.state, n.dims, resume], device=device)
    wp.launch(finish_difs, 1, [n.state, n.dims, resume+n.dims.difs_us], device=device)
    assert int(n.data['state'].numpy()[0, 0]) == ST_BACKOFF
    assert int(n.data['deadline'].numpy()[0, 0]) == resume+n.dims.difs_us
    np.testing.assert_array_equal(n.data['rng'].numpy(), before)
