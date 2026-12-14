"""Aborting a partial DATA or ACK must not erase unrelated retry ownership."""
import pytest
from tests.test_v408_domain4_p1_critical import network, setval
from zhang_xue.gpu.state_v67 import ST_TX, ST_TX_ACK, PKT_DATA, NEVER_US


@pytest.mark.parametrize('state', [ST_TX, ST_TX_ACK])
def test_blackout_preserves_data_custody_and_secondary_backoff(state):
    n = network('cpu')
    for key, index, value in [
        ('state', (0, 0), state), ('deadline', (0, 0), 1001000),
        ('next_hop', (0, 0), 1), ('active_slot', (0, 0), 0),
        ('retries', (0, 0), 2), ('q_used', (0, 0, 0), 1),
        ('q_count', (0, 0), 1), ('q_order', (0, 0, 0), 0),
        ('q_type', (0, 0, 0), PKT_DATA), ('q_src', (0, 0, 0), 0),
        ('q_dst', (0, 0, 0), 1), ('q_seq', (0, 0, 0), 77),
        ('q_pid', (0, 0, 0), 99), ('q_upstream_ttl', (0, 0, 0), 3),
        ('q_expiry', (0, 0, 0), 1100000),
        ('backoff_rem', (0, n.radio_n), 99),
        ('radio_in_blackout_v396', (0, 0), 1),
    ]:
        setval(n, key, index, value)
    n.step(duration_us=10000, max_events=10000)
    assert int(n.data['overflow'].numpy()[0]) == 0
    assert int(n.data['active_slot'].numpy()[0, 0]) == 0
    assert int(n.data['retries'].numpy()[0, 0]) == 2
    assert int(n.data['backoff_rem'].numpy()[0, n.radio_n]) == 99
    assert int(n.data['deadline'].numpy()[0, 0]) == NEVER_US
