"""V327 actual pinned UavNetSim SimPy waiting-list vs Warp exact-expiry boundary.

Source routing/dsdv/dsdv.py::check_waiting_list deletes only when
sim.env.now > creation_time + deadline. If next hop appears at the deadline,
packet is promoted to transmitting_queue, not removed.
"""
from __future__ import annotations
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
from zhang_xue.gpu.network_view_v411_v319_dsdv_poll_waiting_list import NV411_v319_dsdv_poll_waiting_list_0,NV411_v319_dsdv_poll_waiting_list_1
from pathlib import Path
from types import SimpleNamespace
import queue
import sys
import simpy
import pytest
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, PKT_DATA, NEVER_US
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67
from zhang_xue.gpu.kernels.events_v67 import _v319_dsdv_poll_waiting_list

UP=Path(__file__).resolve().parents[1] / "third_party/UavNetSim"
sys.path.insert(0,str(UP))
from routing.dsdv.dsdv import Dsdv

EXACT_DEADLINE_US=10_200_000
GENERATION_US=200_000
PACKET_LIFETIME_US=10_000_000
WAITING_PERIOD_US=600_000


def source_simpy_polls_at_exact_expiry(*, route_available:bool):
    simenv=simpy.Environment(initial_time=EXACT_DEADLINE_US-WAITING_PERIOD_US)
    pkt=SimpleNamespace(creation_time=GENERATION_US,deadline=PACKET_LIFETIME_US)
    radio=SimpleNamespace(sleep=False,waiting_list=[pkt],transmitting_queue=queue.Queue())
    obj=SimpleNamespace(
        my_drone=radio,check_interval=WAITING_PERIOD_US,
        simulator=SimpleNamespace(env=simenv),
        next_hop_selection=lambda p:(route_available,p,False),
    )
    simenv.process(Dsdv.check_waiting_list(obj))
    simenv.run(until=EXACT_DEADLINE_US+1)
    return radio.transmitting_queue.qsize(), len(radio.waiting_list)


@wp.kernel
def _waiting_exact_deadline_cpu(s:NetworkBuffersV67,d:SimDimsV67,route_available:int,out:wp.array2d(dtype=wp.int32)):
    e=wp.tid()
    r=0
    slot=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,r,PKT_DATA,100,0,1,1,EXACT_DEADLINE_US,wp.uint32(1),0,1)
    s.q_expiry[e,r,slot+d.q_cap]=EXACT_DEADLINE_US
    s.now[e]=EXACT_DEADLINE_US
    if route_available!=0:
        s.route_hop[e,r,1]=wp.int8(1)
        s.route_expiry[e,r,1]=NEVER_US
    else:
        s.route_hop[e,r,1]=wp.int8(-1)
        s.route_expiry[e,r,1]=0
    _v319_dsdv_poll_waiting_list(NV411_v319_dsdv_poll_waiting_list_0(now=s.now,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl),NV411_v319_dsdv_poll_waiting_list_1(q_used=s.q_used,route_expiry=s.route_expiry,route_hop=s.route_hop,stats_ttl=s.stats_ttl,tx_arrival_next=s.tx_arrival_next),d,e,r,EXACT_DEADLINE_US)
    out[e,0]=int(s.q_count[e,r])
    out[e,1]=int(s.q_expiry[e,r,slot+d.q_cap])


@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("route_available",[True,False])
def test_pinned_dsdv_exact_expiry_waiting_matches_warp(device,route_available):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA source parity deferred")
    source_q,source_waiting=source_simpy_polls_at_exact_expiry(route_available=route_available)
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
        routing_profile="dsdv",source_multichannel=True,device=device,
    )
    out=wp.zeros((1,2),device=device,dtype=wp.int32)
    wp.launch(_waiting_exact_deadline_cpu,dim=1,
        inputs=[net.state,net.dims,int(route_available),out],device=device)
    count,waiting_tag=map(int,out.numpy()[0].tolist())
    assert source_q==int(route_available)
    assert source_waiting==int(not route_available)
    assert count==1,("Warp incorrectly dropped a packet at EXACT expiry",route_available)
    assert (waiting_tag==0)==route_available
