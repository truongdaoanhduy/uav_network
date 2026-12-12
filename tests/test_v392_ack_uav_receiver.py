"""CPU physical ACK emitter is receiving UAV, not DATA sender; E2E uses owner."""
import numpy as np
import pytest
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US,PKT_DATA,PKT_E2E_ACK,ST_TX
from tests.test_v337_tx_packet_power_audit import _copy_cell,_network_for_data


def _uav_to_peer(receiver_ack_w):
    n=WarpCompressedRadioNetworkV67(num_envs=1,num_uavs=2,grid_w=2,q_cap=16,device='cpu',
      routing_profile='dsdv',cw_inclusive_upper=0,enable_strongest_capture=True,
      upstream_hello_jitter=True,overlap_weighted_sinr_optin=True,decouple_wait_ack=True)
    n.dims.ack_power_control_v392=1
    n.dims.data_power_control=1
    for u in range(3):
        _copy_cell(n,'hello_due',(0,u),NEVER_US)
        _copy_cell(n,'dsdv_purge_due',(0,u),NEVER_US)
    for key,ix,val in (
        ('route_hop',(0,0,1),1),('route_dist',(0,0,1),1),
        ('route_expiry',(0,0,1),NEVER_US),
        ('ack_power_setting_v392',(0,0),.1),
        ('ack_power_setting_v392',(0,1),receiver_ack_w),
        ('data_power_setting',(0,0),.1),
        ('q_count',(0,0),1),('q_used',(0,0,0),1),('q_order',(0,0,0),0),
        ('q_type',(0,0,0),PKT_DATA),('q_src',(0,0,0),0),
        ('q_dst',(0,0,0),1),('q_entries',(0,0,0),1),
        ('q_expiry',(0,0,0),NEVER_US),('q_pid',(0,0,0),1),
        ('q_seq',(0,0,0),1),('q_visited',(0,0,0),1),('q_hops',(0,0,0),0)):
        _copy_cell(n,key,ix,val)
    gains=np.zeros((1,3,3),np.float32)
    gains[0,0,1]=gains[0,1,0]=3.e-11
    n.set_channel_gain(gains)
    for _ in range(170):n.step(duration_us=40,max_events=10000)
    return {k:int(n.data[k].numpy()[0]) for k in (
        'stats_peer','stats_retry','source_direct_ack_phy_ok',
        'source_direct_ack_phy_fail','overflow')},n

def test_receiver_uav_ack_setting_changes_mac_retries_without_sender_action_change():
    weak,wn=_uav_to_peer(.025)
    strong,sn=_uav_to_peer(.1)
    assert weak['stats_peer']==strong['stats_peer']==1
    assert weak['source_direct_ack_phy_fail']>=1
    assert weak['stats_retry']>=1
    assert strong['source_direct_ack_phy_ok']>=1
    assert strong['source_direct_ack_phy_fail']==strong['stats_retry']==0
    assert strong['overflow']==weak['overflow']==0
    assert sn.data['ack_power_setting_v392'].numpy()[0,0]==pytest.approx(.1)
    assert sn.data['ack_power_setting_v392'].numpy()[0,1]==pytest.approx(.1)


def test_e2e_ack_main_frame_uses_its_sender_head_not_data_head():
    n=_network_for_data()
    n.dims.ack_power_control_v392=1
    n.dims.data_power_control=1
    _copy_cell(n,'ack_power_setting_v392',(0,0),.051)
    _copy_cell(n,'data_power_setting',(0,0),.1)
    _copy_cell(n,'q_type',(0,0,0),PKT_E2E_ACK)
    _copy_cell(n,'q_entries',(0,0,0),0)
    powers=[]
    for _ in range(75):
        n.step(duration_us=40,max_events=10000)
        if int(n.data['state'].numpy()[0,0])==ST_TX:
            powers.append(float(n.data['frame_tx_power'].numpy()[0,0]))
    assert powers and all(x==pytest.approx(.051,abs=1.e-6) for x in powers)
