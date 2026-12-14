"""V394 D4 regression: MAC attempt exhaustion, overflow and queue ownership."""
from zhang_xue.gpu.network_view_v418_start_v67 import NV418_start_v67_0,NV418_start_v67_1,NV418_start_v67_2,NV418_start_v67_3
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
from zhang_xue.gpu.network_view_v411_select_routable_slot_v67 import NV411_select_routable_slot_v67_0,NV411_select_routable_slot_v67_1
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
    q=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,0,PKT_DATA,9999,0,1,9999,10000000,wp.uint32(1),0,1)
    s.active_slot[0,0]=wp.int16(q)
    s.state[0,0]=wp.int8(ST_BACKOFF)
    s.deadline[0,0]=100
    _start_v67(NV418_start_v67_0(ack_power_setting_v392=s.ack_power_setting_v392,active_slot=s.active_slot,backoff_rem=s.backoff_rem,data_power_setting=s.data_power_setting,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_offer_pose=s.hello_offer_pose),NV418_start_v67_1(hello_pending=s.hello_pending,hello_power_setting=s.hello_power_setting,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry),NV418_start_v67_2(route_hop=s.route_hop,route_xyz=s.route_xyz,rx_corrupt=s.rx_corrupt,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state),NV418_start_v67_3(stats_retransmit_started_v393=s.stats_retransmit_started_v393,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current),d,0,0,100,1,0,9999,.1,1e-9,1e-12,4.0,wp.uint32(1))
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
    a=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,0,PKT_DATA,101,0,d.gcs_id,101,expiry,wp.uint32(1),0,1)
    b=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,0,PKT_DATA,102,0,d.gcs_id,102,expiry,wp.uint32(1),0,1)
    s.pending_valid[0,0,0]=wp.uint8(1)
    s.pending_seq[0,0,0]=102
    s.pending_dst[0,0,0]=wp.int8(d.gcs_id)
    s.pending_expiry[0,0,0]=expiry
    s.pending_entries[0,0,0]=wp.uint8(1)
    if attempted!=0:s.q_upstream_ttl[0,0,b]=wp.uint16(1)
    _qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,0,PKT_E2E_ACK,201,1,0,201,expiry,wp.uint32(1),0,1)
    out[0]=int(s.pending_valid[0,0,0]);out[1]=int(s.stats_drop[0]);out[2]=int(s.q_count[0,0])

@pytest.mark.parametrize('attempted,expected',[(0,0),(1,2)])
def test_d4_05_eviction_preserves_pending_when_packet_was_sent(attempted,expected):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=2,device='cpu',
       routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    out=wp.zeros(3,dtype=wp.int32,device='cpu')
    wp.launch(_d4_eviction,1,[n.state,n.dims,attempted,out],device='cpu')
    assert out.numpy().tolist()==[expected,1,2]


@wp.kernel
def _d4_retry_bounded(s:NetworkBuffersV67,d:SimDimsV67,attempts:int,out:wp.array(dtype=wp.int32)):
    s.now[0]=100
    q=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,0,PKT_DATA,11,0,1,11,10000000,wp.uint32(1),0,1)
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
    out[0]=_select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,dsdv_purge_due=s.dsdv_purge_due,frozen=s.frozen,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order),NV411_select_routable_slot_v67_1(q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl),d,0,0,100)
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
