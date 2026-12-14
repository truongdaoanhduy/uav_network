"""An interrupted MAC ACK cannot block fresh transmissions after blackout."""
import pytest
from tests.test_v399_blackout_expiry import network, setval
from zhang_xue.gpu.state_v67 import ST_WAIT_ACK, ST_IDLE, NEVER_US, PKT_DATA


@pytest.mark.parametrize('decoupled', [False, True])
def test_blackout_releases_ack_wait_without_losing_data_or_retry_history(decoupled):
    n = network()
    n.dims.decouple_wait_ack = int(decoupled)
    for key, index, value in [
        ('state', (0, 0), ST_IDLE if decoupled else ST_WAIT_ACK),
        ('deadline', (0, 0), NEVER_US if decoupled else 1000100),
        ('wait_ack_deadline', (0, 0), 1000100 if decoupled else NEVER_US),
        ('wait_ack_pid', (0, 0), 77), ('wait_ack_nh', (0, 0), 1),
        ('active_slot', (0, 0), 0), ('retries', (0, 0), 2),
        ('q_used', (0, 0, 0), 1), ('q_count', (0, 0), 1),
        ('q_type', (0, 0, 0), PKT_DATA), ('q_expiry', (0, 0, 0), 1100000),
        ('q_src', (0, 0, 0), 0), ('q_seq', (0, 0, 0), 77),
        ('source_attempt_key', (0, 0, 0, 0), 77),
        ('source_attempt_count', (0, 0, 0, 0), 3),
        ('source_attempt_expiry', (0, 0, 0, 0), 1100000),
    ]:
        setval(n, key, index, value)
    n.step(duration_us=10000, max_events=10000)
    assert not n.data['overflow'].numpy().any()
    assert n.data['state'].numpy()[0, 0] != ST_WAIT_ACK
    assert n.data['wait_ack_deadline'].numpy()[0, 0] == NEVER_US
    assert n.data['wait_ack_pid'].numpy()[0, 0] == -1
    assert n.data['wait_ack_nh'].numpy()[0, 0] == -1
    assert n.data['q_count'].numpy()[0, 0] == 1
    assert n.data['q_seq'].numpy()[0, 0, 0] == 77
    assert n.data['source_attempt_count'].numpy()[0, 0, 0, 0] == 3
    # Completed DATA with an impossible ACK consumes one attempt on entry.
    assert n.data['stats_retry'].numpy()[0] == 1
    assert n.data['retries'].numpy()[0, 0] == 3
