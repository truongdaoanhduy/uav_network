"""Pinned original UavNetSim Dsdv.check_waiting_list 600ms event parity."""
import pytest
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US, ST_IDLE, ST_DIFS, PKT_DATA, DSDV_WAITING_POLL_US
from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE

DEVICES=['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])

def put(net,key,idx,value):
    x=net.data[key].numpy()
    x[idx]=value
    wp.copy(net.data[key],wp.array(x,dtype=net.data[key].dtype,device=net.device))

@pytest.mark.parametrize('device',DEVICES)
def test_missing_route_packet_waits_for_independent_original_600ms_poll(device):
    assert SOURCE['dsdv_waiting_poll_us']==DSDV_WAITING_POLL_US==600_000
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device=device,
        routing_profile='dsdv',cw_inclusive_upper=0,upstream_hello_jitter=True,
        decouple_wait_ack=True,overlap_weighted_sinr_optin=True)
    n.set_channel_gain(np.zeros((1,3,3),dtype=np.float32))
    for radio in range(3):
        put(n,'hello_due',(0,radio),NEVER_US)
    # packet is in transmitting_queue at time0, route initially missing.
    for key,idx,value in (
        ('q_count',(0,0),1),('q_used',(0,0,0),1),('q_order',(0,0,0),0),
        ('q_type',(0,0,0),PKT_DATA),('q_pid',(0,0,0),101),
        ('q_src',(0,0,0),0),('q_dst',(0,0,0),2),('q_seq',(0,0,0),101),
        ('q_expiry',(0,0,0),10_000_000),('q_entries',(0,0,0),1),
    ):
        put(n,key,idx,value)
    n.step(duration_us=100_000,max_events=4096)
    waiting=int(n.data['q_expiry'].numpy()[0,0,n.dims.q_cap])
    assert waiting==600_000
    assert int(n.data['state'].numpy()[0,0])==ST_IDLE
    # Route is now available, but ORIGINAL waiting_list only wakes at 600ms.
    put(n,'route_hop',(0,0,2),2)
    put(n,'route_dist',(0,0,2),1)
    put(n,'route_expiry',(0,0,2),NEVER_US)
    n.step(duration_us=499_999,max_events=4096)
    assert int(n.data['now'].numpy()[0])==599_999
    assert int(n.data['q_expiry'].numpy()[0,0,n.dims.q_cap])==600_000
    assert int(n.data['state'].numpy()[0,0])==ST_IDLE
    # Original DSDV independent coroutine moves packet out of waiting_list.
    n.step(duration_us=1,max_events=4096)
    assert int(n.data['now'].numpy()[0])==600_000
    assert int(n.data['q_expiry'].numpy()[0,0,n.dims.q_cap])==0
    assert int(n.data['state'].numpy()[0,0])==ST_IDLE
    n.step(duration_us=10,max_events=4096)  # source feed admission precedes DIFS
    assert int(n.data['state'].numpy()[0,0])==ST_DIFS
    assert int(n.data['deadline'].numpy()[0,0])==600_060
    assert int(n.data['overflow'].numpy()[0])==0

@pytest.mark.parametrize('device',DEVICES)
def test_if_route_still_missing_waiting_poll_does_not_release(device):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device=device,
        routing_profile='dsdv',decouple_wait_ack=True)
    for radio in range(3):put(n,'hello_due',(0,radio),NEVER_US)
    for key,idx,value in (
        ('q_count',(0,0),1),('q_used',(0,0,0),1),('q_order',(0,0,0),0),
        ('q_type',(0,0,0),PKT_DATA),('q_pid',(0,0,0),101),
        ('q_src',(0,0,0),0),('q_dst',(0,0,0),2),('q_seq',(0,0,0),101),
        ('q_expiry',(0,0,0),10_000_000),
    ):put(n,key,idx,value)
    n.step(duration_us=600_000,max_events=4096)
    assert int(n.data['q_expiry'].numpy()[0,0,n.dims.q_cap])==1_200_000
    assert int(n.data['state'].numpy()[0,0])==ST_IDLE
