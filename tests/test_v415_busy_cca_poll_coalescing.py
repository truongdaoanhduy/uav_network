"""A continuously busy radio must not exhaust the per-tick DES budget by no-op CCA polls."""
import pytest
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US, ST_TX, ST_IDLE, ST_DIFS, NetworkBuffersV67, SimDimsV67
from zhang_xue.gpu.kernels.event_phases_v395 import _barrier2_listen_polls_v395
from zhang_xue.gpu.kernels.event_queue_v383 import _arm_idle_v67
import warp as wp


def _put(n, name, key, value):
    data = n.data[name].numpy().copy()
    data[key] = value
    n.data[name].assign(data)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_long_busy_transmission_does_not_exhaust_poll_budget(device):
    if device.startswith('cuda'):
        import torch
        if not torch.cuda.is_available():
            pytest.skip('CUDA GPU required')
    net = WarpCompressedRadioNetworkV67(1, num_uavs=1, grid_w=2,
        device=device, q_cap=16, routing_profile='neighbor82',
        neighbor82_v377=True, enable_peer_telemetry=True)
    start = 1_000_000
    net.data['now'].fill_(start)
    net.data['hello_due'].fill_(NEVER_US)
    net.data['source_listen_poll_due'].fill_(NEVER_US)
    net.data['radio_in_blackout_v396'].zero_()
    _put(net, 'hello_pending', (0, 0), 1)
    _put(net, 'state', (0, 1), ST_TX)
    _put(net, 'deadline', (0, 1), start + 200_000)
    _put(net, 'gain', (0, 1, 0), 1.e-3)
    net.step(duration_us=150_000, max_events=4096, check_host_guards=False)
    assert int(net.data['overflow'].numpy()[0]) == 0, 'Busy CCA polling exhausted a valid 150ms window'
    assert int(net.data['now'].numpy()[0]) == start + 150_000
    assert int(net.data['event_count'].numpy()[0]) < 4096
    assert int(net.data['source_listen_poll_due'].numpy()[0, net.dims.n_radio]) >= start + 200_000

@wp.kernel
def _cca_poll(s: NetworkBuffersV67, d: SimDimsV67, t: int):
    _barrier2_listen_polls_v395(s, d, 0, t, .1, 1.e-11)
    _arm_idle_v67(s, d, 0, 0, t, .1, 1.e-11)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_first_idle_cca_poll_stays_on_original_slot_grid(device):
    if device.startswith('cuda'):
        import torch
        if not torch.cuda.is_available():
            pytest.skip('CUDA GPU required')
    net = WarpCompressedRadioNetworkV67(1, num_uavs=1, grid_w=2,
        device=device, q_cap=16, routing_profile='neighbor82',
        neighbor82_v377=True, enable_peer_telemetry=True)
    start=1_000_000
    net.data['now'].fill_(start)
    net.data['hello_due'].fill_(NEVER_US)
    net.data['source_listen_poll_due'].fill_(NEVER_US)
    net.data['radio_in_blackout_v396'].zero_()
    _put(net, 'hello_pending', (0, 0), 1)
    _put(net, 'state', (0, 1), ST_TX)
    # TX ends 103us after the first busy poll. First old 20us-slot poll
    # that could see idle is poll+120us, never poll+100us.
    _put(net, 'deadline', (0, 1), start + 113)
    _put(net, 'gain', (0, 1, 0), 1.e-3)
    _put(net, 'backoff_rem', (0, net.dims.n_radio), -1)  # HELLO owner already admitted
    _put(net, 'source_listen_poll_due', (0, net.dims.n_radio), start+10)
    wp.launch(_cca_poll, 1, [net.state,net.dims,start+10],device=device)
    due=int(net.data['source_listen_poll_due'].numpy()[0,net.dims.n_radio])
    assert due==start+130
    _put(net, 'state', (0, 1), ST_IDLE)
    wp.launch(_cca_poll, 1, [net.state,net.dims,due],device=device)
    assert int(net.data['state'].numpy()[0,0])==ST_DIFS
    assert int(net.data['deadline'].numpy()[0,0])==due+net.dims.difs_us
