"""V327 actual pinned UavNetSim SimPy waiting-list vs Warp exact-expiry boundary.

Source routing/dsdv/dsdv.py::check_waiting_list deletes only when
sim.env.now > creation_time + deadline. If next hop appears at the deadline,
packet is promoted to transmitting_queue, not removed.
"""
from __future__ import annotations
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
    slot=_qpush_v67(s,d,e,r,PKT_DATA,100,0,1,1,EXACT_DEADLINE_US,wp.uint32(1),0,1)
    s.q_expiry[e,r,slot+d.q_cap]=EXACT_DEADLINE_US
    s.now[e]=EXACT_DEADLINE_US
    if route_available!=0:
        s.route_hop[e,r,1]=wp.int8(1)
        s.route_expiry[e,r,1]=NEVER_US
    else:
        s.route_hop[e,r,1]=wp.int8(-1)
        s.route_expiry[e,r,1]=0
    _v319_dsdv_poll_waiting_list(s,d,e,r,EXACT_DEADLINE_US)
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
