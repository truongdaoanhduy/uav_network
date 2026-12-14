from zhang_xue.gpu.network_view_v418_prepare_starts_v93 import NV418_prepare_starts_v93_0,NV418_prepare_starts_v93_1,NV418_prepare_starts_v93_2
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_DIFS,PKT_DATA
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67,_source_attempt_bucket_v318
from zhang_xue.gpu.kernels.routing_v312 import _v315_ctrl_enqueue
from zhang_xue.gpu.kernels.events_v67 import _prepare_starts_v93

@wp.kernel
def draw(s:NetworkBuffersV67,d:SimDimsV67,scenario_kind:int,out:wp.array(dtype=wp.int32)):
    s.route_expiry[0,0,1]=1000000;s.route_hop[0,0,1]=wp.int8(1)
    if scenario_kind<2:_v315_ctrl_enqueue(s.dsdv_control_enqueued,s.dsdv_control_lost,s.dsdv_ctrl_arrival,s.dsdv_ctrl_count,s.dsdv_ctrl_head,s.dsdv_ctrl_ids,s.hello_pending,s.hello_rng,s.overflow,s.route_seq,s.stats_control_generated_v312,s.tx_arrival_next,d,0,0,-1,1)
    if scenario_kind>0:
        _qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,0,PKT_DATA,1,0,1,1,10000000,wp.uint32(1),0,0)
        if scenario_kind==1:
            b=_source_attempt_bucket_v318(s.source_attempt_expiry,s.source_attempt_key,0,0,0,1,0)
            s.source_attempt_key[0,0,0,b]=1;s.source_attempt_expiry[0,0,0,b]=1000000
            s.source_attempt_count[0,0,0,b]=wp.uint8(4)
    if scenario_kind==2:s.retries[0,0]=wp.uint8(4)
    s.state[0,0]=wp.int8(ST_DIFS);s.deadline[0,0]=0
    _prepare_starts_v93(NV418_prepare_starts_v93_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_pending=s.hello_pending,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry),NV418_prepare_starts_v93_1(pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,rng=s.rng,route_expiry=s.route_expiry),NV418_prepare_starts_v93_2(route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,state=s.state,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl),d,0,0,.1,1e-8)
    out[0]=s.deadline[0,0]

def wait(scenario_kind):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    o=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(draw,1,inputs=[n.state,n.dims,scenario_kind,o],device='cpu')
    return o.numpy()[0]

def test_older_hello_does_not_use_unrelated_data_attempt_counter():assert wait(0)==wait(1)

def test_new_data_does_not_inherit_unowned_stale_retry_count():assert wait(2)==wait(3)
