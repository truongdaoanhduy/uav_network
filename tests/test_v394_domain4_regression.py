"""Domain4 CPU edge cases: HELLO immutability, DIFS PID ownership, PDR cohorts,
W2 inflight deduplication, and parameterized 8-UAV neighbor telemetry.
"""
from zhang_xue.gpu.network_view_v418_arm_idle_v67 import NV418_arm_idle_v67_0,NV418_arm_idle_v67_1,NV418_arm_idle_v67_2
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (NetworkBuffersV67, SimDimsV67,
    PKT_DATA,PKT_E2E_ACK,ST_TX,ST_IDLE,ST_DIFS,ROUTE_TTL_US)
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67,_qpop_pos_v67
from zhang_xue.gpu.kernels.routing_v312 import _v315_snapshot_hello
from zhang_xue.gpu.kernels.event_queue_v383 import _arm_idle_v67
from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67,inject_v67
from zhang_xue.gpu.kernels.pdr_v251 import pdr_offer_v251,pdr_receive_v251
from zhang_xue.gpu.kernels.mission_v89_hello_peer import capture_hello_offer_v89,observe_hello_peers_v89
from zhang_xue.communication.neighbor_hello_v377 import (NeighborHelloV377,
    encode_neighbor_hello_payload_v377,decode_neighbor_hello_payload_v377)

@wp.kernel
def _hello_immutable(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    s.route_seq[0,0,2]=10
    s.route_dist[0,0,2]=wp.int8(1)
    _v315_snapshot_hello(s.active_slot,s.hello_dv_dist,s.hello_dv_hop,s.hello_dv_mask,s.hello_dv_seq,s.route_dist,s.route_hop,s.route_mask,s.route_seq,s.state,d,0,0)
    s.route_seq[0,0,2]=11
    s.route_dist[0,0,2]=wp.int8(127)
    s.state[0,0]=wp.int8(ST_TX)
    s.active_slot[0,0]=wp.int16(-1)
    _v315_snapshot_hello(s.active_slot,s.hello_dv_dist,s.hello_dv_hop,s.hello_dv_mask,s.hello_dv_seq,s.route_dist,s.route_hop,s.route_mask,s.route_seq,s.state,d,0,0)
    out[0]=int(s.hello_dv_seq[0,0,2]);out[1]=int(s.hello_dv_dist[0,0,2])
    s.state[0,0]=wp.int8(ST_IDLE)
    _v315_snapshot_hello(s.active_slot,s.hello_dv_dist,s.hello_dv_hop,s.hello_dv_mask,s.hello_dv_seq,s.route_dist,s.route_hop,s.route_mask,s.route_seq,s.state,d,0,0)
    out[2]=int(s.hello_dv_seq[0,0,2]);out[3]=int(s.hello_dv_dist[0,0,2])

def test_d4_03_dv_hello_snapshot_cannot_mutate_while_on_air():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    out=wp.zeros(4,dtype=wp.int32,device='cpu')
    wp.launch(_hello_immutable,1,[n.state,n.dims,out],device='cpu')
    assert out.numpy().tolist()==[10,1,11,127]

@wp.kernel
def _check_backoff_owner(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int64)):
    s.now[0]=100
    s.route_hop[0,0,1]=wp.int8(1)
    s.route_expiry[0,0,1]=10_000_000
    _qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,0,PKT_DATA,501,0,1,501,10_000_000,wp.uint32(1),0,1)
    _arm_idle_v67(NV418_arm_idle_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_pending=s.hello_pending,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries),NV418_arm_idle_v67_1(pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry),NV418_arm_idle_v67_2(route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl,wait_ack_deadline=s.wait_ack_deadline),d,0,0,100,.1,1e-8)
    # Finish the 10us feed admission before testing DIFS interruption.
    s.now[0]=110
    s.source_listen_poll_due[0,d.n_radio]=2000000000
    _arm_idle_v67(NV418_arm_idle_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_pending=s.hello_pending,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries),NV418_arm_idle_v67_1(pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry),NV418_arm_idle_v67_2(route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl,wait_ack_deadline=s.wait_ack_deadline),d,0,0,110,.1,1e-8)
    out[0]=wp.int64(s.rng[0,0]);out[1]=wp.int64(s.backoff_rem[0,0]);out[2]=wp.int64(s.backoff_rem[0,d.n_radio]);out[3]=wp.int64(s.deadline[0,0])
    s.state[0,0]=wp.int8(ST_IDLE)   # channel interrupted the DIFS
    s.now[0]=400
    _arm_idle_v67(NV418_arm_idle_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_pending=s.hello_pending,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries),NV418_arm_idle_v67_1(pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry),NV418_arm_idle_v67_2(route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl,wait_ack_deadline=s.wait_ack_deadline),d,0,0,400,.1,1e-8)
    out[4]=wp.int64(s.rng[0,0]);out[5]=wp.int64(s.backoff_rem[0,0]);out[6]=wp.int64(s.backoff_rem[0,d.n_radio]);out[7]=wp.int64(s.deadline[0,0])
    _qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,0,0,PKT_E2E_ACK,502,0,1,502,10_000_000,wp.uint32(1),0,1)
    # Transfer ownership only after the old admitted FIFO frame is removed.
    _qpop_pos_v67(s.q_count,s.q_order,s.q_used,0,0,0)
    s.active_slot[0,0]=wp.int16(-1)
    s.state[0,0]=wp.int8(ST_IDLE)
    s.now[0]=800
    _arm_idle_v67(NV418_arm_idle_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_pending=s.hello_pending,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries),NV418_arm_idle_v67_1(pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry),NV418_arm_idle_v67_2(route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl,wait_ack_deadline=s.wait_ack_deadline),d,0,0,800,.1,1e-8)
    out[8]=wp.int64(s.rng[0,0]);out[9]=wp.int64(s.backoff_rem[0,d.n_radio])

def test_d4_09_difs_interrupt_retains_pid_and_rng_then_new_packet_redraws():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    out=wp.zeros(10,dtype=wp.int64,device='cpu')
    wp.launch(_check_backoff_owner,1,[n.state,n.dims,out],device='cpu')
    a=out.numpy().tolist()
    assert a[0]==a[4] and a[1]==a[5] and a[2]==a[6]==501,a
    # D4-12: draw only at DIFS expiry, not in _arm_idle.
    # A different owner updates PID but must not advance RNG yet.
    assert a[9]==502 and a[8]==a[4],a

@wp.kernel
def _negative_born_offer(s:NetworkBuffersV67):
    s.now[0]=100
    pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,0,0,11,5_000_000)
    pdr_receive_v251(s.now,s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_received,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,0,0,11,5_000_000)

def test_d4_17_negative_born_safe_legacy_bucket_and_mode2_default():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu')
    assert int(n.data['pdr_cohort_v308_enabled'].numpy()[0])==0
    wp.launch(_negative_born_offer,1,[n.state],device='cpu')
    assert int(n.data['pdr_invalid'].numpy()[0,0])==0
    assert int(n.data['pdr_gcs_received'].numpy()[0])==1
    d=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    assert int(d.data['pdr_cohort_v308_enabled'].numpy()[0])==1
    with pytest.raises(ValueError,match='cohort'):
        WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
                                     routing_profile='dsdv',pdr_cohort_v308_optin=False)


def test_d4_12_w2_all_snapshot_in_flight_not_reported_as_new_dirty():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
       window_per_destination=2,k_entries=1,enable_data_mule=False)
    s=n.data
    wp.to_torch(s['ledger_gen'])[0,0,0,0]=9
    dst=wp.array(np.array([[2,-1]],dtype=np.int32),dtype=wp.int32,device='cpu')
    wp.launch(inject_v67,(1,2),inputs=[n.state,n.dims,dst],device='cpu')
    assert int(s['pending_valid'].numpy()[0,0,2:4].sum())==1
    wp.launch(compute_dirty_dest_v67,(1,2,3),inputs=[n.state,n.dims],device='cpu')
    assert int(s['dirty_dest'].numpy()[0,0,2])==0
    wp.to_torch(s['ledger_gen'])[0,0,0,1]=10
    wp.launch(compute_dirty_dest_v67,(1,2,3),inputs=[n.state,n.dims],device='cpu')
    assert int(s['dirty_dest'].numpy()[0,0,2])==1


def test_d4_10_8uav_codec_capture_and_telemetry_no_truth_from_other_actor():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=8,grid_w=2,device='cpu',routing_profile='dsdv')
    pos=np.zeros((1,9,3),dtype=np.float32)
    vel=np.zeros((1,8,2),dtype=np.float32)
    pos[0,6,:2]=[50.,30.]
    vel[0,6]=[7.,-3.]
    pos_wp=wp.array(pos,dtype=wp.float32,device='cpu')
    vel_wp=wp.array(vel,dtype=wp.float32,device='cpu')
    wp.launch(capture_hello_offer_v89,(1,9),inputs=[n.state,pos_wp,vel_wp],device='cpu')
    np.testing.assert_allclose(n.data['hello_offer_pose'].numpy()[0,6,:],[50.,30.,7.,-3.])
    # Merely having the sender in true geometry cannot leak to observed peers.
    obs=wp.zeros((1,8,549),dtype=wp.float32,device='cpu')
    wp.launch(observe_hello_peers_v89,(1,8),inputs=[n.state,pos_wp,vel_wp,obs,40.],device='cpu')
    assert obs.numpy()[0,7,514+4]==0
    codec=NeighborHelloV377(sender_id=8,sequence=2,x_m=1.,y_m=2.,vx_mps=3.,vy_mps=4.,timestamp_us=5)
    encoded=encode_neighbor_hello_payload_v377(codec,max_radio_id=8)
    assert decode_neighbor_hello_payload_v377(encoded,max_radio_id=8)==codec
    with pytest.raises(ValueError):decode_neighbor_hello_payload_v377(encoded)
