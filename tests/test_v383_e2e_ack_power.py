"""E2E ACK fixed power must not depend on either learned-power flag."""
import pytest
from tests.test_v337_tx_packet_power_audit import _network_for_data, _copy_cell
from zhang_xue.gpu.state_v67 import ST_TX, PKT_E2E_ACK

@pytest.mark.parametrize('hello',[0,1])
@pytest.mark.parametrize('data',[0,1])
def test_application_ack_real_tx_uses_ack_power_with_all_learning_modes(hello,data):
    n=_network_for_data()
    n.dims.hello_power_control=hello
    n.dims.data_power_control=data
    n.dims.ack_tx_power_w=.5
    _copy_cell(n,'data_power_setting',(0,0),.025)
    _copy_cell(n,'q_type',(0,0,0),PKT_E2E_ACK)
    _copy_cell(n,'q_entries',(0,0,0),0)
    powers=[]
    for _ in range(60):
        n.step(duration_us=40,max_events=10000)
        if int(n.data['state'].numpy()[0,0])==ST_TX:
            powers.append(float(n.data['frame_tx_power'].numpy()[0,0]))
    assert powers and all(abs(p-.5)<1e-6 for p in powers)
