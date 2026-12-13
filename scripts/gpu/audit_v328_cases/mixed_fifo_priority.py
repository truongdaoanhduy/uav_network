"""V328 audit of original UavNetSim mixed queue versus Warp priority, CPU only.

This test does not assert equivalence (we are checking for mismatches).
Source Drone.feed_packet consumes transmitting_queue.get FIFO; V327 Warp
chooses HELLO whenever hello_pending before considering queued DATA.
"""
from __future__ import annotations
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2

import queue
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67, SimDimsV67, PKT_DATA, NEVER_US
)
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67
from zhang_xue.gpu.kernels.routing_v312 import _v315_ctrl_enqueue
from tests.test_v308_upstream_simpy_timeline_parity import _trace_warp_events

@wp.kernel
def setup_data_first_hello_second(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    for r in range(d.n_radio):
        s.hello_due[e,r]=NEVER_US
        s.dsdv_purge_due[e,r]=NEVER_US
    s.route_hop[e,0,2]=wp.int8(2)
    s.route_dist[e,0,2]=wp.int8(1)
    s.route_expiry[e,0,2]=NEVER_US
    slot=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,0,PKT_DATA,101,0,2,101,10_000_000,wp.uint32(1),0,1)
    # Relative enqueue order is DATA then HELLO.
    _v315_ctrl_enqueue(s.dsdv_control_enqueued,s.dsdv_control_lost,s.dsdv_ctrl_arrival,s.dsdv_ctrl_count,s.dsdv_ctrl_head,s.dsdv_ctrl_ids,s.hello_pending,s.hello_rng,s.overflow,s.route_seq,s.stats_control_generated_v312,s.tx_arrival_next,d,e,0,-201,1)


def run():
    srcq=queue.Queue()
    srcq.put(("DATA",101))
    srcq.put(("HELLO",201))
    native_first=srcq.get()
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
        routing_profile="dsdv",source_multichannel=True,device="cpu",
        cw_inclusive_upper=0,
    )
    wp.launch(setup_data_first_hello_second,dim=1,inputs=[net.state,net.dims],device="cpu")
    net.set_channel_gain(np.zeros((1,3,3),np.float32))
    trace=_trace_warp_events(net,stop_time_us=1200,max_steps=400)
    starts=[x for x in trace["tx_starts"] if x["radio"]==0 and x["state"]=="TX"]
    warp_first=starts[0] if starts else None
    print("SOURCE_MIXED_FIFO_FIRST",native_first)
    print("WARP_FIRST",warp_first)
    print("COUNTERS",trace["ending_stats"])
    if warp_first is None:raise RuntimeError("No TX observed")
    assert native_first==("DATA",101)
    assert int(warp_first["next_hop"])==-1, "Expected HELLO preemption in V327"
    assert int(warp_first["tx_pkt_id"])==201
    print("CONFIRMED_SOURCE_V327_MIXED_FIFO_PRIORITY_DIVERGENCE")

if __name__=="__main__":
    run()
