from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
import pytest
import warp as wp
from zhang_xue.gpu.kernels.routing_v312 import _v315_ctrl_enqueue
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_DATA,PKT_E2E_ACK,ST_IDLE
from zhang_xue.gpu.kernels.mac_storage_v383 import _qpush_v67

@wp.kernel
def queued_duplicate(s:NetworkBuffersV67,d:SimDimsV67,duplicate:int,out:wp.array(dtype=wp.int32)):
    r=d.gcs_id
    a=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,r,PKT_E2E_ACK,1,r,0,1,10000000,wp.uint32(1),0,0)
    b=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,r,PKT_E2E_ACK,2,r,0,1 if duplicate!=0 else 2,10000000,wp.uint32(1),0,0)
    out[0]=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,r,PKT_E2E_ACK,3,r,0,1 if duplicate!=0 else 3,10000000,wp.uint32(1),0,0)

@wp.kernel
def frozen_or_dsdv(s:NetworkBuffersV67,d:SimDimsV67,frozen:int,out:wp.array(dtype=wp.int32)):
    for i in range(d.q_cap):
        _qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,0,PKT_DATA,i,0,1,i+1,10000000,wp.uint32(1),0,0)
    s.state[0,0]=wp.int8(ST_IDLE);s.frozen[0,0]=wp.uint8(frozen);s.backoff_rem[0,0]=11
    out[0]=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,0,PKT_E2E_ACK,3,0,1,3,10000000,wp.uint32(1),0,0)

def network(neighbor=True,qcap=2,priority=False,coalesce=False):
    return WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=qcap,device='cpu',
        routing_profile='neighbor82' if neighbor else 'dsdv',neighbor82_v377=neighbor,enable_peer_telemetry=neighbor,
        dsdv_app_ack_priority_v388=priority,coalesce_queued_app_ack_v388=coalesce)


def test_gcs_duplicate_app_ack_is_coalesced_in_the_real_ack_only_queue():
    n=network(coalesce=True);out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(queued_duplicate,1,inputs=[n.state,n.dims,1,out],device='cpu')
    assert out.numpy()[0]==0
    assert n.data['q_count'].numpy()[0,2]==1
    assert n.data['stats_drop'].numpy()[0]==0

@pytest.mark.parametrize('qcap',[1,2])
def test_frozen_idle_preserves_contention_head_but_allows_safe_tail_eviction(qcap):
    n=network(qcap=qcap);out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(frozen_or_dsdv,1,inputs=[n.state,n.dims,1,out],device='cpu')
    assert out.numpy()[0]==(-1 if qcap==1 else 1)
    assert n.data['q_seq'].numpy()[0,0,0]==1
    assert n.data['backoff_rem'].numpy()[0,0]==11


def test_dsdv_custom_app_ack_can_evict_safe_data_tail():
    n=network(neighbor=False,priority=True);out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(frozen_or_dsdv,1,inputs=[n.state,n.dims,0,out],device='cpu')
    assert out.numpy()[0]==1
    assert n.data['q_seq'].numpy()[0,0,:2].tolist()==[1,3]


def test_finite_ack_queue_does_not_evict_unrelated_ack_to_claim_success():
    n=network();out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(queued_duplicate,1,inputs=[n.state,n.dims,0,out],device='cpu')
    assert out.numpy()[0]==-1
    assert n.data['q_count'].numpy()[0,2]==2
    assert n.data['stats_drop'].numpy()[0]==1

@wp.kernel
def hello_fifo(s:NetworkBuffersV67,d:SimDimsV67):
    _v315_ctrl_enqueue(s.dsdv_control_enqueued,s.dsdv_control_lost,s.dsdv_ctrl_arrival,s.dsdv_ctrl_count,s.dsdv_ctrl_head,s.dsdv_ctrl_ids,s.hello_pending,s.hello_rng,s.overflow,s.route_seq,s.stats_control_generated_v312,s.tx_arrival_next,d,0,d.gcs_id,-1,1)


def test_source_gcs_hello_is_in_control_fifo_not_an_app_queue_victim():
    n=network()
    wp.launch(hello_fifo,1,inputs=[n.state,n.dims],device='cpu')
    assert n.data['dsdv_ctrl_count'].numpy()[0,2]==1
    assert n.data['q_count'].numpy()[0,2]==0

@pytest.mark.parametrize('key',['dsdv_app_ack_priority_v388','coalesce_queued_app_ack_v388'])
def test_new_ack_policy_flags_reject_numeric_boolean_aliases(key):
    with pytest.raises(ValueError,match='bool'):
        WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv',**{key:1})
