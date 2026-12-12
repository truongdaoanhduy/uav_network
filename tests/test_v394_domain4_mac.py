"""V394 D4 regression: MAC attempt exhaustion, overflow and queue ownership."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (NetworkBuffersV67,SimDimsV67,PKT_DATA,
    PKT_E2E_ACK, ST_BACKOFF, ST_DIFS, NEVER_US, SOURCE_ATTEMPT_CAP)
from zhang_xue.gpu.kernels.mac_v67 import _start_v67,_qpush_v67
from zhang_xue.gpu.kernels.event_queue_v383 import _select_routable_slot_v67

@wp.kernel
def _d4_start_full(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    s.now[0]=100
    q=_qpush_v67(s,d,0,0,PKT_DATA,9999,0,1,9999,10000000,wp.uint32(1),0,1)
    s.active_slot[0,0]=wp.int16(q)
    s.state[0,0]=wp.int8(ST_BACKOFF)
    s.deadline[0,0]=100
    _start_v67(s,d,0,0,100,1,0,9999,.1,1e-9,1e-12,4.0,wp.uint32(1))
    out[0]=int(s.overflow[0]);out[1]=int(s.state[0,0]);out[2]=int(s.deadline[0,0])
    out[3]=int(s.q_upstream_ttl[0,0,q]);out[4]=int(s.stats_retransmit_started_v393[0])


def test_d4_01_full_attempt_table_preflight_before_any_mutation():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    assert SOURCE_ATTEMPT_CAP==512
    n.data['source_attempt_key'].numpy()[0,0,0,:]=np.arange(1,513,dtype=np.int32)
    n.data['source_attempt_expiry'].numpy()[0,0,0,:]=10_000_000
    out=wp.zeros(5,dtype=wp.int32,device='cpu')
    wp.launch(_d4_start_full,1,[n.state,n.dims,out],device='cpu')
    a=out.numpy().tolist()
    assert a[0]==1
    assert a[1:]==[ST_BACKOFF,100,0,0],a

@wp.kernel
def _d4_eviction(s:NetworkBuffersV67,d:SimDimsV67,attempted:int,out:wp.array(dtype=wp.int32)):
    s.now[0]=1000000
    expiry=11000000
    a=_qpush_v67(s,d,0,0,PKT_DATA,101,0,d.gcs_id,101,expiry,wp.uint32(1),0,1)
    b=_qpush_v67(s,d,0,0,PKT_DATA,102,0,d.gcs_id,102,expiry,wp.uint32(1),0,1)
    s.pending_valid[0,0,0]=wp.uint8(1)
    s.pending_seq[0,0,0]=102
    s.pending_dst[0,0,0]=wp.int8(d.gcs_id)
    s.pending_expiry[0,0,0]=expiry
    s.pending_entries[0,0,0]=wp.uint8(1)
    if attempted!=0:s.q_upstream_ttl[0,0,b]=wp.uint16(1)
    _qpush_v67(s,d,0,0,PKT_E2E_ACK,201,1,0,201,expiry,wp.uint32(1),0,1)
    out[0]=int(s.pending_valid[0,0,0]);out[1]=int(s.stats_drop[0]);out[2]=int(s.q_count[0,0])

@pytest.mark.parametrize('attempted,expected',[(0,0),(1,1)])
def test_d4_05_eviction_preserves_pending_when_packet_was_sent(attempted,expected):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=2,device='cpu',
       routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    out=wp.zeros(3,dtype=wp.int32,device='cpu')
    wp.launch(_d4_eviction,1,[n.state,n.dims,attempted,out],device='cpu')
    assert out.numpy().tolist()==[expected,1,2]


@wp.kernel
def _d4_retry_bounded(s:NetworkBuffersV67,d:SimDimsV67,attempts:int,out:wp.array(dtype=wp.int32)):
    s.now[0]=100
    q=_qpush_v67(s,d,0,0,PKT_DATA,11,0,1,11,10000000,wp.uint32(1),0,1)
    s.route_expiry[0,0,1]=10000000
    s.route_hop[0,0,1]=wp.int8(1)
    # Packet's MAC transient retry counter was cleared during route loss,
    # but its attempt registry is intact (mode-2 UavNetSim source semantics).
    s.retries[0,0]=wp.uint8(0)
    b=11%SOURCE_ATTEMPT_CAP
    s.source_attempt_key[0,0,0,b]=11
    s.source_attempt_expiry[0,0,0,b]=10000000
    s.source_attempt_count[0,0,0,b]=wp.uint8(attempts)
    from_slot=0
    out[0]=from_slot
    out[0]=_select_routable_slot_v67(s,d,0,0,100)
    out[1]=int(s.q_count[0,0]);out[2]=int(s.stats_drop[0]);out[3]=int(s.stats_ttl[0])


@pytest.mark.parametrize('attempts,expected_count,expected_drop',[(0,1,0),(2,1,0),(3,0,1)])
def test_d4_04_retry_budget_survives_route_loss(attempts,expected_count,expected_drop):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    n.dims.max_retx=3
    out=wp.zeros(4,dtype=wp.int32,device='cpu')
    wp.launch(_d4_retry_bounded,1,[n.state,n.dims,attempts,out],device='cpu')
    assert int(out.numpy()[1])==expected_count
    assert int(out.numpy()[2])==expected_drop
    assert int(out.numpy()[3])==0
