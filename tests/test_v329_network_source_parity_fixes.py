"""V329 positive CPU regression oracles for fixed V328 source divergences.

Original V328 scripts intentionally assert DIFFERENCE and are preserved as
historical negative controls; their AssertionError is expected after a fix.
Pinned third_party/UavNetSim SHA c2703f24.
"""
from __future__ import annotations
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
from zhang_xue.gpu.network_view_v411_select_routable_slot_v67 import NV411_select_routable_slot_v67_0,NV411_select_routable_slot_v67_1
from zhang_xue.gpu.network_view_v411_v319_dsdv_poll_waiting_list import NV411_v319_dsdv_poll_waiting_list_0,NV411_v319_dsdv_poll_waiting_list_1

import numpy as np
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, PKT_DATA
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67, _v329_exact_delivered
from zhang_xue.gpu.kernels.routing_v312 import _v315_ctrl_enqueue
from zhang_xue.gpu.kernels.events_v67 import _select_routable_slot_v67, _v319_dsdv_poll_waiting_list
from zhang_xue.gpu.kernels.pdr_v251 import pdr_offer_v251
from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67, resolve_compact3_v67, inject_v67
from tests.test_v308_upstream_simpy_timeline_parity import _trace_warp_events
from scripts.gpu.audit_v328_cases.mixed_fifo_priority import setup_data_first_hello_second
from scripts.gpu.audit_v328_cases.exact_expiry_send import source_feed_packet_at_exact_deadline, warp_select_packet_at_exact_expiry
from scripts.gpu.audit_v328_cases.dsdv_max_metric import original_route, warp_route
from scripts.gpu.audit_v328_cases.late_receive_expiry import original_late_reception, warp_late_finish
from scripts.gpu.audit_v328_cases.pdr_offer_action_gate import source_record_no_route


@wp.kernel
def _hello_before_data(s: NetworkBuffersV67, d: SimDimsV67):
    e=wp.tid()
    for r in range(d.n_radio):
        s.hello_due[e,r]=2_000_000_000
        s.dsdv_purge_due[e,r]=2_000_000_000
    _v315_ctrl_enqueue(s.dsdv_control_enqueued,s.dsdv_control_lost,s.dsdv_ctrl_arrival,s.dsdv_ctrl_count,s.dsdv_ctrl_head,s.dsdv_ctrl_ids,s.hello_pending,s.hello_rng,s.overflow,s.route_seq,s.stats_control_generated_v312,s.tx_arrival_next,d,e,0,-201,1)
    s.route_hop[e,0,2]=wp.int8(2)
    s.route_expiry[e,0,2]=2_000_000_000
    _qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,0,PKT_DATA,101,0,2,101,10_000_000,wp.uint32(1),0,1)


def _start_first(hello_first: bool):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
                                     routing_profile="dsdv",source_multichannel=True,
                                     device="cpu",cw_inclusive_upper=0)
    fn=_hello_before_data if hello_first else setup_data_first_hello_second
    wp.launch(fn,dim=1,inputs=[net.state,net.dims],device="cpu")
    net.set_channel_gain(np.zeros((1,3,3),np.float32))
    trace=_trace_warp_events(net,stop_time_us=1000,max_steps=400)
    return [x for x in trace["tx_starts"] if x["radio"]==0 and x["state"]=="TX"][0]


def test_mixed_source_fifo_both_orders():
    a=_start_first(False)
    b=_start_first(True)
    assert (a["next_hop"],a["tx_pkt_id"]) == (2,101), a
    assert (b["next_hop"],b["tx_pkt_id"]) == (-1,201), b


def test_exact_send_expiry_matches_source():
    called,native_len=source_feed_packet_at_exact_deadline()
    net=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,q_cap=8,k_entries=1,
                                     routing_profile="dsdv",source_multichannel=True,device="cpu")
    out=wp.zeros((3,),dtype=wp.int32,device="cpu")
    wp.launch(warp_select_packet_at_exact_expiry,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    assert called==[] and native_len==0
    assert list(map(int,out.numpy()))==[-1,0,1]


def test_route_metric_seven_matches_source():
    assert original_route()==[0,7,10,0]
    wr=warp_route()
    assert wr["distance"]==7 and wr["hop"]==0


def test_data_late_rx_matches_source_delivery():
    assert original_late_reception()==1
    net=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,q_cap=8,k_entries=1,
                                     routing_profile="dsdv",source_multichannel=True,device="cpu")
    gain=np.zeros((1,2,2),np.float32)
    gain[0,0,1]=gain[0,1,0]=1e-6
    net.set_channel_gain(gain)
    out=wp.zeros((3,),dtype=wp.int32,device="cpu")
    wp.launch(warp_late_finish,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    got=list(map(int,out.numpy()))
    assert got[0]==1 and got[1]==0 and got[2]>10_000_100, got


@wp.kernel
def _dedup_probe(s: NetworkBuffersV67,d: SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    for seq in range(1,18):
        out[seq-1]=_v329_exact_delivered(s.dsdv_delivered_bitmap,s.overflow,e,d.gcs_id,0,seq)
    out[17]=_v329_exact_delivered(s.dsdv_delivered_bitmap,s.overflow,e,d.gcs_id,0,1)
    out[18]=_v329_exact_delivered(s.dsdv_delivered_bitmap,s.overflow,e,d.gcs_id,0,16384)
    out[19]=_v329_exact_delivered(s.dsdv_delivered_bitmap,s.overflow,e,d.gcs_id,0,16384)


def test_dsdv_bitmap_exact_after_17_and_at_capacity():
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=2,q_cap=8,
                                     routing_profile="dsdv",source_multichannel=True,device="cpu")
    out=wp.zeros(20,dtype=wp.int32,device="cpu")
    wp.launch(_dedup_probe,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    vals=list(map(int,out.numpy()))
    assert vals[:17]==[0]*17 and vals[17:]==[1,0,1], vals
    assert net.data["overflow"].numpy().tolist()==[0]


@wp.kernel
def _dedup_out_of_range(s: NetworkBuffersV67,d: SimDimsV67):
    e=wp.tid()
    _v329_exact_delivered(s.dsdv_delivered_bitmap,s.overflow,e,d.gcs_id,0,16385)


def test_out_of_range_dedup_fails_closed():
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=2,q_cap=8,
                                     routing_profile="dsdv",source_multichannel=True,device="cpu")
    wp.launch(_dedup_out_of_range,dim=1,inputs=[net.state,net.dims],device="cpu")
    assert net.data["overflow"].numpy().tolist()==[1]


def test_no_route_request_visible_but_not_offered():
    assert source_record_no_route()==1
    net=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,q_cap=8,k_entries=1,
                                     routing_profile="dsdv",source_multichannel=True,device="cpu")
    net.dims.enable_pdr_audit=1
    gen=net.data["ledger_gen"].numpy()
    gen[0,0,0,0]=1
    wp.copy(net.data["ledger_gen"],wp.array(gen,dtype=net.data["ledger_gen"].dtype,device="cpu"))
    wp.launch(compute_dirty_dest_v67,dim=(1,1,2),inputs=[net.state,net.dims],device="cpu")
    action=wp.array(np.array([[1]],dtype=np.int32),dtype=wp.int32,device="cpu")
    pos=wp.zeros((1,1,2),dtype=wp.float32,device="cpu")
    dest=wp.zeros((1,1),dtype=wp.int32,device="cpu")
    wp.launch(resolve_compact3_v67,dim=(1,1),inputs=[net.state,net.dims,action,pos,dest],device="cpu")
    wp.launch(inject_v67,dim=(1,1),inputs=[net.state,net.dims,dest],device="cpu")
    assert net.data["pdr_gcs_requested"].numpy().tolist()==[1]
    assert net.data["pdr_gcs_offered"].numpy().tolist()==[0]
    assert dest.numpy().tolist()==[[-1]]


@wp.kernel
def _queue_reentry_after_hello(s: NetworkBuffersV67,d: SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    s.dsdv_purge_due[e,0+d.n_radio]=600_000
    phys=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,0,PKT_DATA,101,0,d.gcs_id,101,10_000_000,wp.uint32(1),0,1)
    _select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,dsdv_purge_due=s.dsdv_purge_due,frozen=s.frozen,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order),NV411_select_routable_slot_v67_1(q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl),d,e,0,0)
    out[0]=s.q_expiry[e,0,phys+d.q_cap]
    _v315_ctrl_enqueue(s.dsdv_control_enqueued,s.dsdv_control_lost,s.dsdv_ctrl_arrival,s.dsdv_ctrl_count,s.dsdv_ctrl_head,s.dsdv_ctrl_ids,s.hello_pending,s.hello_rng,s.overflow,s.route_seq,s.stats_control_generated_v312,s.tx_arrival_next,d,e,0,-201,1)
    s.route_hop[e,0,d.gcs_id]=wp.int8(d.gcs_id)
    s.route_expiry[e,0,d.gcs_id]=2_000_000_000
    _v319_dsdv_poll_waiting_list(NV411_v319_dsdv_poll_waiting_list_0(now=s.now,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl),NV411_v319_dsdv_poll_waiting_list_1(q_used=s.q_used,route_expiry=s.route_expiry,route_hop=s.route_hop,stats_ttl=s.stats_ttl,tx_arrival_next=s.tx_arrival_next),d,e,0,600_000)
    out[1]=s.q_expiry[e,0,phys+d.q_cap]
    out[2]=s.dsdv_ctrl_arrival[e,0,int(s.dsdv_ctrl_head[e,0])]
    out[3]=s.q_arrival[e,0,phys]


def test_dsdv_waiting_reentry_rejoins_tail_after_already_queued_hello():
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
                                     routing_profile="dsdv",source_multichannel=True,device="cpu")
    out=wp.zeros(4,dtype=wp.int32,device="cpu")
    wp.launch(_queue_reentry_after_hello,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    first_wait,wait_after,hello_ticket,data_ticket=map(int,out.numpy())
    assert first_wait==600_000
    assert wait_after==0
    assert hello_ticket < data_ticket, (hello_ticket,data_ticket)


@wp.kernel
def _register_late_offer(s: NetworkBuffersV67,d: SimDimsV67):
    e=wp.tid()
    s.pdr_cohort_v308_enabled[e]=1
    pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,0,43,10_000_000)


def test_late_source_data_included_in_pdr_numerator():
    net=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,q_cap=8,k_entries=1,
                                     routing_profile="dsdv",source_multichannel=True,device="cpu")
    net.dims.enable_pdr_audit=1
    gain=np.zeros((1,2,2),np.float32)
    gain[0,0,1]=gain[0,1,0]=1e-6
    net.set_channel_gain(gain)
    wp.launch(_register_late_offer,dim=1,inputs=[net.state,net.dims],device="cpu")
    out=wp.zeros(3,dtype=wp.int32,device="cpu")
    wp.launch(warp_late_finish,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    assert int(net.data["pdr_gcs_offered"].numpy()[0])==1
    assert int(net.data["pdr_gcs_received"].numpy()[0])==1
    assert not np.any(net.data["pdr_invalid"].numpy())

@wp.kernel
def _waiting_return_fifo_two_data(s: NetworkBuffersV67,d: SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    s.dsdv_purge_due[e,0+d.n_radio]=600_000
    s.route_hop[e,0,1]=wp.int8(1)
    s.route_expiry[e,0,1]=2_000_000_000
    old=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,0,PKT_DATA,101,0,d.gcs_id,101,10_000_000,wp.uint32(1),0,1)
    selected=_select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,dsdv_purge_due=s.dsdv_purge_due,frozen=s.frozen,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order),NV411_select_routable_slot_v67_1(q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl),d,e,0,0)
    newer=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,0,PKT_DATA,102,0,1,102,10_000_000,wp.uint32(1),0,1)
    out[0]=selected
    s.route_hop[e,0,d.gcs_id]=wp.int8(d.gcs_id)
    s.route_expiry[e,0,d.gcs_id]=2_000_000_000
    _v319_dsdv_poll_waiting_list(NV411_v319_dsdv_poll_waiting_list_0(now=s.now,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl),NV411_v319_dsdv_poll_waiting_list_1(q_used=s.q_used,route_expiry=s.route_expiry,route_hop=s.route_hop,stats_ttl=s.stats_ttl,tx_arrival_next=s.tx_arrival_next),d,e,0,600_000)
    out[1]=int(s.q_order[e,0,0])
    out[2]=int(s.q_order[e,0,1])
    out[3]=_select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,dsdv_purge_due=s.dsdv_purge_due,frozen=s.frozen,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order),NV411_select_routable_slot_v67_1(q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl),d,e,0,600_000)
    out[4]=old
    out[5]=newer


def test_waiting_list_reentry_preserves_fifo_among_two_data_packets():
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
                                     routing_profile="dsdv",source_multichannel=True,device="cpu")
    out=wp.zeros(6,dtype=wp.int32,device="cpu")
    wp.launch(_waiting_return_fifo_two_data,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    orig_sel,front,back,selected,old,newer=map(int,out.numpy())
    assert orig_sel == -1
    assert (front,back,selected)==(newer,old,newer), (front,back,selected,old,newer)

@wp.kernel
def _metric_reset_fixture(s: NetworkBuffersV67,d: SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    s.now[e]=1_000_000
    s.pdr_gcs_requested[e]=5
    s.pdr_gcs_admitted[e]=4
    s.pdr_gcs_offered[e]=4
    s.pdr_gcs_received[e]=2
    out[e]=_v329_exact_delivered(s.dsdv_delivered_bitmap,s.overflow,e,d.gcs_id,0,7)


@wp.kernel
def _test_delivered_after_reset(s: NetworkBuffersV67,d: SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    out[e]=_v329_exact_delivered(s.dsdv_delivered_bitmap,s.overflow,e,d.gcs_id,0,7)


def test_reset_rolls_up_all_gcs_denominators_and_clears_dedup_bitmap():
    from zhang_xue.gpu.metrics_v313 import read_production_metrics
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
                                     routing_profile="dsdv",source_multichannel=True,
                                     pdr_cohort_v308_optin=True,device="cpu")
    net.dims.enable_pdr_audit=1
    out=wp.zeros(1,dtype=wp.int32,device="cpu")
    wp.launch(_metric_reset_fixture,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    assert out.numpy().tolist()==[0]
    wp.launch(_test_delivered_after_reset,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    assert out.numpy().tolist()==[1]
    net.reset(np.array([1],dtype=np.uint8))
    m=read_production_metrics(net)
    assert m["completed_gcs_action_requests"]==5
    assert m["completed_gcs_data_admitted_to_tx_queue"]==4
    assert m["completed_gcs_offered"]==4
    assert m["completed_gcs_received"]==2
    assert m["all_at_stop_gcs_action_requests"]==5
    assert m["all_at_stop_gcs_data_admitted_to_tx_queue"]==4
    assert net.data["pdr_gcs_requested"].numpy().tolist()==[0]
    assert net.data["pdr_gcs_admitted"].numpy().tolist()==[0]
    wp.launch(_test_delivered_after_reset,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    assert out.numpy().tolist()==[0]
