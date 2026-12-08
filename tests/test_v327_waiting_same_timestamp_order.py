"""V327 original SimPy event tie ordering at exact 600ms DSDV waiting poll.

In source, waiting coroutine schedules its t=600ms event at t=0.
A PHY completion scheduled only at t=599640us for t=600000us is inserted
later in SimPy's same-time event queue. Source waiting poll happens first.
Warp's source DSDV pipeline polls before finishing same-time PHY frames.
"""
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


def source_same_timestamp_order():
    env=simpy.Environment()
    status={"route":False,"log":[]}
    pkt=SimpleNamespace(creation_time=0,deadline=10_000_000)
    q=queue.Queue()
    node=SimpleNamespace(sleep=False,waiting_list=[pkt],transmitting_queue=q)
    def choose(p):
        status["log"].append(("poll_while_route_known",env.now,status["route"]))
        return bool(status["route"]),p,False
    stub=SimpleNamespace(my_drone=node,check_interval=600_000,
                         simulator=SimpleNamespace(env=env),next_hop_selection=choose)
    # This registration happens at t=0, scheduling a 600ms callback.
    env.process(Dsdv.check_waiting_list(stub))
    def phy_arrival():
        yield env.timeout(599_640)
        # Equivalent PHY 360us frame finishing at exactly the polling tick.
        yield env.timeout(360)
        status["route"]=True
        status["log"].append(("route_update",env.now,True))
    env.process(phy_arrival())
    env.run(until=1_200_001)
    return status["log"],q.qsize(),len(node.waiting_list)


@wp.kernel
def warp_same_timestamp_order(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array2d(dtype=wp.int32)):
    e=wp.tid()
    slot=_qpush_v67(s,d,e,0,PKT_DATA,44,0,1,1,10_000_000,wp.uint32(1),0,1)
    s.q_expiry[e,0,slot+d.q_cap]=600_000
    s.now[e]=600_000
    s.route_hop[e,0,1]=wp.int8(-1)
    s.route_expiry[e,0,1]=0
    _v319_dsdv_poll_waiting_list(s,d,e,0,600_000)
    out[e,0]=int(s.q_expiry[e,0,slot+d.q_cap])
    # PHY HELLO finishes at the same microsecond, after waiting poll.
    s.route_hop[e,0,1]=wp.int8(1)
    s.route_expiry[e,0,1]=NEVER_US
    _v319_dsdv_poll_waiting_list(s,d,e,0,1_200_000)
    out[e,1]=int(s.q_expiry[e,0,slot+d.q_cap])
    out[e,2]=int(s.q_count[e,0])


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_source_waiting_poll_before_hello_decode_at_same_timestamp(device):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA deferred")
    log,qsize,waiting=source_same_timestamp_order()
    assert log[0]==("poll_while_route_known",600_000,False),log
    assert log[1]==("route_update",600_000,True),log
    assert log[2]==("poll_while_route_known",1_200_000,True),log
    assert (qsize,waiting)==(1,0)
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
        routing_profile="dsdv",source_multichannel=True,device=device,
    )
    out=wp.zeros((1,3),dtype=wp.int32,device=device)
    wp.launch(warp_same_timestamp_order,dim=1,inputs=[net.state,net.dims,out],device=device)
    tag_first,tag_after,cnt=map(int,out.numpy()[0].tolist())
    assert tag_first==1_200_000
    assert tag_after==0
    assert cnt==1
