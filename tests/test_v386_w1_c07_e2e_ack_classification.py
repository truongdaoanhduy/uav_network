"""HELLO/DATA power toggles cannot reclassify application E2E ACK as DATA."""
import pytest
from tests.test_v337_tx_packet_power_audit import _network_for_data,_copy_cell
from zhang_xue.gpu.state_v67 import PKT_E2E_ACK


@pytest.mark.parametrize('h,d',[(0,0),(1,0),(0,1),(1,1)])
def test_unicast_e2e_ack_is_residual_ack_airtime_not_data(h,d):
    n=_network_for_data()
    n.dims.hello_power_control=h
    n.dims.data_power_control=d
    n.dims.ack_tx_power_w=.5
    _copy_cell(n,'q_type',(0,0,0),PKT_E2E_ACK)
    _copy_cell(n,'q_entries',(0,0,0),0)
    max_tx=max_data=max_hello=0
    for _ in range(60):
        n.step(duration_us=40,max_events=10000)
        max_tx=max(max_tx,int(n.data['tx_airtime'].numpy()[0,0]))
        max_data=max(max_data,int(n.data['data_tx_airtime_us'].numpy()[0,0]))
        max_hello=max(max_hello,int(n.data['hello_tx_airtime_us'].numpy()[0,0]))
    assert max_tx>0
    assert max_data==0,(max_tx,max_data)
    assert max_hello==0
    assert n.data['overflow'].numpy()[0]==0
