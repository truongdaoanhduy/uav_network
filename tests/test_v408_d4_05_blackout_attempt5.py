"""V408 D4-05 blackout interrupted attempt-5 rollback and E2E grace."""
from zhang_xue.gpu.network_view_v411_select_routable_slot_v67 import NV411_select_routable_slot_v67_0,NV411_select_routable_slot_v67_1
import pytest
import numpy as np
import warp as wp
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX,ST_IDLE,PKT_DATA,NEVER_US
from zhang_xue.gpu.kernels.mac_storage_v383 import _source_attempt_bucket_v318
from zhang_xue.gpu.kernels.event_queue_v383 import _select_routable_slot_v67
from tests.test_v408_domain4_p1_critical import network,setval

@wp.kernel
def _seed_bucket(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    b=_source_attempt_bucket_v318(s.source_attempt_expiry,s.source_attempt_key,e,0,0,77,int(s.now[e]))
    if b>=0:
        s.source_attempt_key[e,0,0,b]=77
        s.source_attempt_expiry[e,0,0,b]=int(s.now[e])+100000
        s.source_attempt_count[e,0,0,b]=wp.uint8(5)

@wp.kernel
def _read_bucket(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    b=_source_attempt_bucket_v318(s.source_attempt_expiry,s.source_attempt_key,e,0,0,77,int(s.now[e]))
    out[e]=int(s.source_attempt_count[e,0,0,b]) if b>=0 else -1

@wp.kernel
def _choose(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    out[e]=_select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,dsdv_purge_due=s.dsdv_purge_due,frozen=s.frozen,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order),NV411_select_routable_slot_v67_1(q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl),d,e,0,int(s.now[e]))

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d4_05_blackout_aborted_attempt5_is_not_spent(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast only')
    n=network(device)
    n.dims.max_retx=5
    setup=[
        ('state',(0,0),ST_TX),('deadline',(0,0),1001000),
        ('next_hop',(0,0),1),('tx_pkt_id',(0,0),99),
        ('active_slot',(0,0),0),('retries',(0,0),4),
        ('q_used',(0,0,0),1),('q_count',(0,0),1),
        ('q_order',(0,0,0),0),('q_type',(0,0,0),PKT_DATA),
        ('q_src',(0,0,0),0),('q_dst',(0,0,0),1),
        ('q_pid',(0,0,0),99),('q_seq',(0,0,0),77),
        ('q_upstream_ttl',(0,0,0),5),('q_expiry',(0,0,0),1100000),
        ('route_expiry',(0,0,1),1100000),('route_hop',(0,0,1),1),
        ('radio_in_blackout_v396',(0,0),1)]
    for k,idx,v in setup:setval(n,k,idx,v)
    wp.launch(_seed_bucket,1,[n.state,n.dims],device=device)
    before=wp.zeros(1,dtype=wp.int32,device=device)
    wp.launch(_read_bucket,1,[n.state,n.dims,before],device=device)
    assert before.numpy()[0]==5
    n.step(duration_us=10000,max_events=10000)
    assert int(n.data['overflow'].numpy()[0])==0
    assert int(n.data['q_count'].numpy()[0,0])==1
    assert int(n.data['q_upstream_ttl'].numpy()[0,0,0])==4
    after=wp.zeros(1,dtype=wp.int32,device=device)
    wp.launch(_read_bucket,1,[n.state,n.dims,after],device=device)
    assert after.numpy()[0]==4
    assert int(n.data['active_slot'].numpy()[0,0])==-1
    assert int(n.data['retries'].numpy()[0,0])==0
    assert int(n.data['state'].numpy()[0,0])==ST_IDLE
    setval(n,'radio_in_blackout_v396',(0,0),0)
    selected=wp.zeros(1,dtype=wp.int32,device=device)
    wp.launch(_choose,1,[n.state,n.dims,selected],device=device)
    assert int(selected.numpy()[0])==0
    assert int(n.data['stats_drop'].numpy()[0])==0
