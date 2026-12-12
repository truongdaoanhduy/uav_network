"""V308 CPU parity opt-in, NOT an IEEE 802.11 MAC standard claim."""
import numpy as np
import pytest
from zhang_xue.communication.common import Packet, PKT_DATA, PACKET_TTL_US, ST_IDLE, ST_SIFS_ACK
from zhang_xue.communication.network import SevenRadioCsmaCaNetwork

def net(flag=False,full=True):
    n=SevenRadioCsmaCaNetwork(
        num_uavs=2,queue_cap=1, tx_power_w=0.1, buildings=(),
        blackout_centers=(), cpu_ack_requires_relay_admission_optin=flag)
    n.reset(np.array([[0.0,0.0,50.0],[100.0,0.0,50.0],[200.0,0.0,0.0]]),episode_id=1)
    n.radios[0].active_next_hop=1
    if full:
        pkt=Packet(pkt_id=99,episode_id=1,pkt_type=PKT_DATA,
            app_src=1,app_dst=2,app_seq=99,create_us=0,
            expire_us=PACKET_TTL_US)
        assert n._enqueue_packet_internal(1,pkt)
    n.radios[1].mac_state=ST_IDLE
    return n

def pkt():
    return Packet(pkt_id=1001,episode_id=1,pkt_type=PKT_DATA,
        app_src=0,app_dst=2,app_seq=101,create_us=0,
        expire_us=PACKET_TTL_US,hop_cnt=0,visited_mask=1)

def test_legacy_cpu_ack_full_queue_behavior_is_preserved():
    n=net(False,True)
    n._handle_rx_frame(rx=1,prev_hop=0,pkt=pkt())
    assert n.radios[1].mac_state==ST_SIFS_ACK
    assert n.radios[1].ack_pend_pkt_id==1001

def test_optin_cpu_ack_uses_hop_admission_full_queue():
    n=net(True,True)
    n._handle_rx_frame(rx=1,prev_hop=0,pkt=pkt())
    assert n.radios[1].mac_state==ST_IDLE
    assert n.radios[1].ack_pend_pkt_id==-1

def test_optin_cpu_ack_after_successful_relay_enqueue():
    n=net(True,False)
    n._handle_rx_frame(rx=1,prev_hop=0,pkt=pkt())
    assert n.radios[1].mac_state==ST_SIFS_ACK
    assert n.radios[1].ack_pend_pkt_id==1001
    assert len(n.radios[1].queue)==1

def test_optin_cpu_ack_on_duplicate_admitted_packet():
    n=net(True,False);p=pkt()
    n.radios[1].dedup_ids.append(p.pkt_id)
    n._handle_rx_frame(rx=1,prev_hop=0,pkt=p)
    assert n.radios[1].mac_state==ST_SIFS_ACK

def test_optin_cpu_flag_requires_real_bool():
    with pytest.raises(ValueError,match="cpu_ack_requires_relay_admission_optin"):
        net(flag=1)
