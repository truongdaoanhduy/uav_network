"""Blackout stores live DATA; it cannot resurrect expired queue or ACK state."""
import numpy as np
import pytest
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US, PKT_DATA, PKT_E2E_ACK


def setval(n, key, index, value):
    a = n.data[key].numpy().copy()
    a[index] = value
    n.data[key].assign(a)


def network(device='cpu'):
    n = WarpCompressedRadioNetworkV67(1, num_uavs=1, grid_w=2, device=device,
        q_cap=16, routing_profile='neighbor82', neighbor82_v377=True, enable_peer_telemetry=True)
    for key in ('hello_due', 'source_listen_poll_due', 'dsdv_purge_due'):
        n.data[key].fill_(NEVER_US)
    n.data['now'].fill_(1000000)
    setval(n, 'radio_in_blackout_v396', (0, 0), 1)
    return n


@pytest.mark.parametrize('offset', [-1, 0, 100])
@pytest.mark.parametrize('kind', [PKT_DATA, PKT_E2E_ACK])
def test_blackout_extends_live_data_and_application_ack_queue_entries(offset, kind):
    n = network()
    expiry = 1000000 + offset
    for key, index, value in [
        ('q_used', (0, 0, 0), 1), ('q_count', (0, 0), 1),
        ('q_type', (0, 0, 0), kind), ('q_expiry', (0, 0, 0), expiry),
        ('q_src', (0, 0, 0), 0), ('q_seq', (0, 0, 0), 77),
    ]:
        setval(n, key, index, value)
    n.step(duration_us=10000, max_events=10000)
    assert not n.data['overflow'].numpy().any()
    after = int(n.data['q_expiry'].numpy()[0, 0, 0])
    if offset > 0:
        assert after == expiry + 10000
    else:
        assert after <= expiry


@pytest.mark.parametrize('offset', [-1, 0, 100])
def test_blackout_does_not_resurrect_expired_pending_watermarks(offset):
    n = network()
    expiry = 1000000 + offset
    setval(n, 'pending_valid', (0, 0, 0), 1)
    setval(n, 'pending_expiry', (0, 0, 0), expiry)
    n.step(duration_us=10000, max_events=10000)
    assert not n.data['overflow'].numpy().any()
    after = int(n.data['pending_expiry'].numpy()[0, 0, 0])
    if offset > 0:
        assert after == expiry + 10000
    else:
        assert after <= expiry or not n.data['pending_valid'].numpy()[0, 0, 0]
