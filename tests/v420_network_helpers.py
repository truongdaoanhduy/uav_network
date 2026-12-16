"""Real bounded FIFO operations shared by V420 regression kernels."""
import warp as wp
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_DATA,PKT_E2E_ACK,ST_TX,ST_DIFS
from zhang_xue.gpu.kernels.mac_storage_v383 import _qpush_v67
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2

@wp.func
def push(s:NetworkBuffersV67,d:SimDimsV67,ptype:int,pid:int,seq:int)->int:
    return _qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,0,ptype,pid,0,d.gcs_id,seq,s.now[0]+10000000,wp.uint32(1),0,1,int(s.backoff_rem[0,d.n_radio]))

@wp.kernel
def duplicate_active_ack(s:NetworkBuffersV67,d:SimDimsV67):
    slot=push(s,d,PKT_E2E_ACK,101,41)
    s.active_slot[0,0]=wp.int16(slot)
    s.state[0,0]=wp.int8(ST_TX)
    push(s,d,PKT_E2E_ACK,102,41)

@wp.kernel
def overflow_while_tail_contends(s:NetworkBuffersV67,d:SimDimsV67):
    push(s,d,PKT_DATA,100,40)
    push(s,d,PKT_DATA,101,41)
    owner=push(s,d,PKT_DATA,102,42)
    s.state[0,0]=wp.int8(ST_DIFS)
    s.backoff_rem[0,d.n_radio]=102
    s.active_slot[0,0]=wp.int16(-1)
    push(s,d,PKT_E2E_ACK,103,43)
