"""Blackout converts a completed unacknowledged TX into one failed attempt."""
import pytest
from zhang_xue.gpu.state_v67 import ST_WAIT_ACK, PKT_DATA
from tests.test_v408_domain4_p1_critical import network, setval


@pytest.mark.parametrize('used', [1, 5])
def test_blackout_ack_wait_accounts_retry_and_drops_exhausted_fifo_immediately(used):
    n = network('cpu')
    n.dims.max_retx = 5
    for key, index, value in [
        ('state', (0, 0), ST_WAIT_ACK), ('deadline', (0, 0), 1001000),
        ('wait_ack_deadline', (0, 0), 1001000), ('wait_ack_pid', (0, 0), 99),
        ('active_slot', (0, 0), 0), ('retries', (0, 0), used - 1),
        ('q_used', (0, 0, 0), 1), ('q_count', (0, 0), 1),
        ('q_order', (0, 0, 0), 0), ('q_type', (0, 0, 0), PKT_DATA),
        ('q_src', (0, 0, 0), 0), ('q_dst', (0, 0, 0), 1),
        ('q_seq', (0, 0, 0), 77), ('q_pid', (0, 0, 0), 99),
        ('q_upstream_ttl', (0, 0, 0), used), ('q_expiry', (0, 0, 0), 1100000),
        ('radio_in_blackout_v396', (0, 0), 1),
    ]:
        setval(n, key, index, value)
    n.step(duration_us=10000, max_events=10000)
    assert int(n.data['overflow'].numpy()[0]) == 0
    assert int(n.data['stats_retry'].numpy()[0]) == 1
    assert int(n.data['q_count'].numpy()[0, 0]) == (0 if used == 5 else 1)
    assert int(n.data['stats_drop'].numpy()[0]) == (1 if used == 5 else 0)
    if used < 5:
        assert int(n.data['active_slot'].numpy()[0, 0]) == 0
        assert int(n.data['retries'].numpy()[0, 0]) == used
    n.step(duration_us=10000, max_events=10000)
    assert int(n.data['stats_retry'].numpy()[0]) == 1
