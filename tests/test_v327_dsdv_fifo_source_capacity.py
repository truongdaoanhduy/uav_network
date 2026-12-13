"""V327 source queue.Queue admission vs bounded Warp DSDV control FIFO.

Original drone.transmitting_queue is queue.Queue() without maxsize, so
33 generated DSDV HELLO packets are all enqueued, including when MAC
blocked. Stress 33 on Warp CPU: V326 32-slot FIFO loses the 33rd.
V327 expands this bounded resource and keeps fail-closed on true overload.
"""
import queue
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67, SimDimsV67, DSDV_CTRL_CAP,
)
from zhang_xue.gpu.kernels.routing_v312 import _v315_ctrl_enqueue

@wp.kernel
def _burst_controls(s:NetworkBuffersV67,d:SimDimsV67,n:int):
    e=wp.tid()
    for k in range(n):
        # Explicit source channel to isolate queue admission from RNG.
        _v315_ctrl_enqueue(s.dsdv_control_enqueued,s.dsdv_control_lost,s.dsdv_ctrl_arrival,s.dsdv_ctrl_count,s.dsdv_ctrl_head,s.dsdv_ctrl_ids,s.hello_pending,s.hello_rng,s.overflow,s.route_seq,s.stats_control_generated_v312,s.tx_arrival_next,d,e,0,k+1,1)


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_33_control_hellos_match_source_unbounded_queue(device):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA deferred")
    native=queue.Queue()  # UavNetSim entities/drone.py
    for i in range(33):
        native.put(("immediate",i+1))
    assert native.qsize()==33
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=6,grid_w=2,q_cap=64,k_entries=1,
        device=device,routing_profile="dsdv",source_multichannel=True,
    )
    wp.launch(_burst_controls,dim=1,inputs=[net.state,net.dims,33],device=device)
    assert int(net.data["dsdv_ctrl_count"].numpy()[0,0])==33
    assert int(net.data["overflow"].numpy()[0])==0
    assert int(net.data["dsdv_control_lost"].numpy()[0])==0


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_control_fifo_full_capacity_then_fail_closed(device):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA deferred")
    assert DSDV_CTRL_CAP>=200
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=6,grid_w=2,q_cap=64,k_entries=1,
        device=device,routing_profile="dsdv",source_multichannel=True,
    )
    wp.launch(_burst_controls,dim=1,inputs=[net.state,net.dims,DSDV_CTRL_CAP],device=device)
    assert int(net.data["overflow"].numpy()[0])==0
    assert int(net.data["dsdv_ctrl_count"].numpy()[0,0])==DSDV_CTRL_CAP
    wp.launch(_burst_controls,dim=1,inputs=[net.state,net.dims,1],device=device)
    assert int(net.data["overflow"].numpy()[0])==1
    assert int(net.data["dsdv_control_lost"].numpy()[0])==1
    assert int(net.data["dsdv_ctrl_count"].numpy()[0,0])==DSDV_CTRL_CAP
