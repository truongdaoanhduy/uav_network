"""Count actual DATA retransmission starts, separate ACK-timeout/drop events."""
import numpy as np
from tests.test_v337_tx_packet_power_audit import _network_for_data, _copy_cell


def _trace_low_ack(ack_w):
    net=_network_for_data()
    net.dims.ack_tx_power_w=ack_w
    net.dims.data_power_control=1
    _copy_cell(net,'data_power_setting',(0,0),.1)
    net.set_channel_gain(np.array([[[0.,3.e-11],[3.e-11,0.]]],dtype=np.float32))
    for _ in range(450):
        net.step(duration_us=40,max_events=10000)
    return net


def test_phy_retry_starts_are_different_from_ack_timeout_count():
    weak=_trace_low_ack(.025)
    timeouts=int(weak.data['stats_retry'].numpy()[0])
    actual=int(weak.data['stats_retransmit_started_v393'].numpy()[0])
    drops=int(weak.data['stats_drop'].numpy()[0])
    assert drops>=1
    assert timeouts>=actual+1, (timeouts,actual,drops)
    assert actual>=1


def test_no_retransmissions_on_good_ack_link():
    strong=_trace_low_ack(.1)
    assert int(strong.data['stats_retransmit_started_v393'].numpy()[0])==0
    assert int(strong.data['stats_retry'].numpy()[0])==0
