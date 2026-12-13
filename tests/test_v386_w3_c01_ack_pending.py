"""W3-C01: evicted DATA must not retain the E2E pending watermark for ten seconds."""
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_DATA,PKT_E2E_ACK,ST_DIFS,ST_BACKOFF
from zhang_xue.gpu.kernels.mac_storage_v383 import _qpush_v67


@wp.kernel
def _queue_full(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32),contending:int):
    e=wp.tid()
    a=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,0,PKT_DATA,101,0,1,1,9_000_000,wp.uint32(1),0,4)
    b=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,0,PKT_DATA,102,0,1,2,9_000_000,wp.uint32(1),0,5)
    s.pending_valid[e,0,0]=wp.uint8(1)
    s.pending_seq[e,0,0]=2
    s.pending_dst[e,0,0]=wp.int8(1)
    s.pending_entries[e,0,0]=wp.uint8(5)
    s.pending_expiry[e,0,0]=9_000_000
    if contending!=0:
        s.state[e,0]=wp.int8(contending)
        s.active_slot[e,0]=wp.int16(-1)
    out[e]=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,0,PKT_E2E_ACK,103,0,1,3,9_000_000,wp.uint32(1),0,0)


def _run(contending=0):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=2,device='cpu',
        routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(_queue_full,dim=1,inputs=[n.state,n.dims,out,int(contending)],device='cpu')
    s=n.data;cnt=int(s['q_count'].numpy()[0,0]);order=s['q_order'].numpy()[0,0,:cnt]
    seqs=[int(s['q_seq'].numpy()[0,0,int(o)]) for o in order]
    return n,int(out.numpy()[0]),seqs


def test_ack_eviction_releases_exact_pending_snapshot():
    n,ack,seqs=_run()
    assert ack>=0 and seqs==[1,3]
    assert n.data['pending_valid'].numpy()[0,0,0]==0
    assert n.data['pending_entries'].numpy()[0,0,0]==0
    assert n.data['pending_expiry'].numpy()[0,0,0]==0
    assert n.data['stats_drop'].numpy()[0]==1


def test_contending_state_protects_head_but_releases_tail_for_ack():
    # V386 rejected the ACK even though the contending head was untouched.
    # V387 changes the expected behavior: protect queue head, not whole radio.
    for state in (ST_DIFS,ST_BACKOFF):
        n,ack,seqs=_run(state)
        assert ack>=0 and seqs==[1,3]
        assert n.data['pending_valid'].numpy()[0,0,0]==0
        assert n.data['stats_drop'].numpy()[0]==1
