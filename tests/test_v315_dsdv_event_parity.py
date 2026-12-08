"""Source DSDV 0.5s purge, immediate HELLO flooding, pending-control FIFO.

Tests intentionally demand behavior that old V312 lacks. Upstream SimPy class
is the oracle for route poison / triggered-HELLO generation and rebroadcast.
"""
from pathlib import Path
from types import SimpleNamespace
import queue
import sys
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US, ROUTE_TTL_US, DSDV_CTRL_CAP

UP=Path(__file__).resolve().parents[1]/'third_party/UavNetSim'
DEVICES=['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])


def put(net,key,index,value):
    arr=net.data[key].numpy()
    arr[index]=value
    wp.copy(net.data[key],wp.array(arr,dtype=net.data[key].dtype,device=net.device))


def make_net(device='cpu',radios=3):
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=radios-1,grid_w=2,q_cap=16,
        device=device,seed=44,routing_profile='dsdv',
        cw_inclusive_upper=0,enable_strongest_capture=True,
        upstream_hello_jitter=True,decouple_wait_ack=True,
        overlap_weighted_sinr_optin=True,
    )
    for r in range(radios):
        put(net,'hello_due',(0,r),NEVER_US) # isolate purge timer
    return net


def test_original_simpy_purge_returns_trigger_and_poison_metric():
    sys.path.insert(0,str(UP))
    from routing.dsdv.dsdv_routing_table import DsdvRoutingTable
    env=SimpleNamespace(now=0)
    node=SimpleNamespace(identifier=0)
    route=DsdvRoutingTable(env,node)
    route.table[1]=[1,1,2,0]
    route.table[2]=[1,2,2,0]
    env.now=2_500_000
    assert route.purge()==1
    for dst in (1,2):
        assert route.table[dst][1]==float('inf')
        assert route.table[dst][2]==3
        assert route.table[dst][3]==2_500_000


@pytest.mark.parametrize('device',DEVICES)
def test_upstream_independent_purge_triggers_hello_without_periodic_due(device):
    net=make_net(device)
    put(net,'now',(0,),2_000_000)
    put(net,'route_hop',(0,0,1),1)
    put(net,'route_dist',(0,0,1),1)
    put(net,'route_seq',(0,0,1),2)
    put(net,'route_expiry',(0,0,1),2_000_000)
    put(net,'route_hop',(0,0,2),1)
    put(net,'route_dist',(0,0,2),2)
    put(net,'route_seq',(0,0,2),2)
    put(net,'route_expiry',(0,0,2),2_000_000)
    put(net,'dsdv_purge_due',(0,0),2_500_000)
    # no neighboring links, packets remain queued/in the radio.
    net.set_channel_gain(np.zeros((1,3,3),np.float32))
    net.step(duration_us=500_000,max_events=4096)
    assert int(net.data['route_hop'].numpy()[0,0,1])==-1
    assert int(net.data['route_hop'].numpy()[0,0,2])==-1
    assert int(net.data['route_seq'].numpy()[0,0,1])==3
    assert int(net.data['route_seq'].numpy()[0,0,2])==3
    assert int(net.data['dsdv_trigger_generated'].numpy()[0])==1
    assert int(net.data['hello_due'].numpy()[0,0])==NEVER_US
    assert int(net.data['overflow'].numpy()[0])==0


@pytest.mark.parametrize('device',DEVICES)
def test_source_triggered_hello_floods_to_neighbor_and_dedups(device):
    net=make_net(device)
    # 0 <-> 1 <-> 2; no 0->2 link.
    gain=np.zeros((1,3,3),np.float32)
    for i,j in ((0,1),(1,2)):
        gain[0,i,j]=gain[0,j,i]=9.88096121e-9
    net.set_channel_gain(gain)
    put(net,'now',(0,),2_000_000)
    put(net,'route_hop',(0,0,1),1)
    put(net,'route_dist',(0,0,1),1)
    put(net,'route_seq',(0,0,1),2)
    put(net,'route_expiry',(0,0,1),2_000_000)
    put(net,'dsdv_purge_due',(0,0),2_500_000)
    net.step(duration_us=1_000_000,max_events=4096)
    assert int(net.data['dsdv_trigger_generated'].numpy()[0])>=1
    assert int(net.data['dsdv_trigger_rebroadcast'].numpy()[0])>=1
    assert int(net.data['dsdv_trigger_rx'].numpy()[0])>=1
    assert int(net.data['overflow'].numpy()[0])==0


@pytest.mark.parametrize('device',DEVICES)
def test_control_queue_preserves_multiple_generated_hellos(device):
    # Even while MAC is backlogged, 500ms-period HELLOs must not be silently
    # collapsed into one pending boolean. Upstream has a real packet queue.
    net=make_net(device,radios=2)
    put(net,'hello_due',(0,0),0)
    put(net,'hello_due',(0,1),0)
    net.step(duration_us=2_000_000,max_events=4096)
    assert int(net.data['dsdv_control_enqueued'].numpy()[0])>=8
    assert int(net.data['dsdv_control_lost'].numpy()[0])==0
    assert int(net.data['overflow'].numpy()[0])==0


@pytest.mark.parametrize('device',DEVICES)
def test_real_simpy_dsdv_generated_packet_timeline_vs_warp_no_rf_reception(device):
    """Same 3-radio topology, 2.5s, 0 PHY arrivals. Compare source-generated
    packet-type/time/count and poisoned route sequence. This is an actual
    original Dsdv SimPy event schedule, not an invented Python model."""
    import simpy
    sys.path.insert(0,str(UP))
    from routing.dsdv.dsdv import Dsdv
    from utils import config
    orig_id=config.GL_ID_HELLO_PACKET
    try:
        config.GL_ID_HELLO_PACKET=0
        env=simpy.Environment()
        sim=SimpleNamespace(env=env,seed=44,
            metrics=SimpleNamespace(control_packet_num=0))
        sim.drones=[
            SimpleNamespace(identifier=i,simulator=sim,
                channel_assigner=SimpleNamespace(channel_assign=lambda:1),
                transmitting_queue=queue.Queue(),sleep=False,waiting_list=[])
            for i in range(3)
        ]
        original=[Dsdv(sim,d) for d in sim.drones]
        original[0].routing_table.table[1]=[1,1,2,0]
        original[0].routing_table.table[2]=[1,2,2,0]
        env.run(until=2_500_001)
        records=[
            (i,p.type,int(p.creation_time),int(p.packet_id))
            for i,node in enumerate(sim.drones)
            for p in list(node.transmitting_queue.queue)
        ]
        periods=[r for r in records if r[1]=='periodic']
        triggers=[r for r in records if r[1]=='immediate']
        assert len(periods)==15,periods
        assert len(triggers)==1,triggers
        assert triggers[0][0]==0 and triggers[0][2]==2_500_000
        assert sim.metrics.control_packet_num==16
        assert original[0].routing_table.table[1][2]==3
        assert original[0].routing_table.table[2][2]==3

        net=make_net(device,radios=3)
        for r in range(3):
            put(net,'hello_due',(0,r),0)
        for dst,dist in ((1,1),(2,2)):
            put(net,'route_hop',(0,0,dst),1)
            put(net,'route_dist',(0,0,dst),dist)
            put(net,'route_seq',(0,0,dst),2)
            put(net,'route_expiry',(0,0,dst),2_000_000)
        net.set_channel_gain(np.zeros((1,3,3),np.float32))
        net.step(duration_us=2_500_001,max_events=4096)
        # Native original DSDV and GPU Warp generated the SAME 16 packet
        # control events and one 2.5s triggered purge despite distinct RNG.
        assert int(net.data['stats_control_generated_v312'].numpy()[0])==sim.metrics.control_packet_num
        assert int(net.data['dsdv_trigger_generated'].numpy()[0])==len(triggers)
        assert int(net.data['route_seq'].numpy()[0,0,1])==3
        assert int(net.data['route_seq'].numpy()[0,0,2])==3
        assert int(net.data['overflow'].numpy()[0])==0
    finally:
        config.GL_ID_HELLO_PACKET=orig_id


@pytest.mark.parametrize('device',DEVICES)
def test_real_source_immediate_duplicate_id_forwarded_once_like_warp(device):
    from types import SimpleNamespace
    import simpy
    sys.path.insert(0,str(UP))
    from routing.dsdv.dsdv import Dsdv
    from routing.dsdv.dsdv_packet import DsdvHelloPacket
    from utils import config
    env=simpy.Environment()
    sim=SimpleNamespace(env=env,seed=44,
                        metrics=SimpleNamespace(control_packet_num=0))
    sim.drones=[
        SimpleNamespace(identifier=i,simulator=sim,
                        channel_assigner=SimpleNamespace(channel_assign=lambda:1),
                        transmitting_queue=queue.Queue(),
                        sleep=False,waiting_list=[])
        for i in range(3)
    ]
    src=[Dsdv(sim,node) for node in sim.drones]
    packet=DsdvHelloPacket(
        src_drone=sim.drones[0],creation_time=0,
        id_hello_packet=214,hello_packet_length=config.HELLO_PACKET_LENGTH,
        packet_type='immediate',routing_table=src[0].routing_table.table,
        simulator=sim,channel_id=1)
    packet.transmission_mode=1
    for _ in range(2):
        received=src[1].packet_reception(packet,0)
        with pytest.raises(StopIteration):
            next(received)
    assert src[1].processed_hello_packet==[214]
    forward=list(sim.drones[1].transmitting_queue.queue)
    assert len(forward)==1 and forward[0].packet_id==214
    assert sim.metrics.control_packet_num==1

    net=make_net(device,radios=3)
    put(net,'dsdv_active_trigger_id',(0,0),214)
    # A received DSDV packet from radio0; direct injection is a PHY-success
    # oracle, then the original forwarding rule applies exactly once.
    from zhang_xue.gpu.kernels.routing_v312 import v312_inject_decoded_hello_test
    for _ in range(2):
        wp.launch(v312_inject_decoded_hello_test,dim=1,
                  inputs=[net.state,net.dims,1,0],device=device)
        wp.synchronize_device(device)
    assert int(net.data['dsdv_trigger_rebroadcast'].numpy()[0])==1
    assert int(net.data['dsdv_ctrl_count'].numpy()[0,1])==1
    assert int(net.data['dsdv_ctrl_ids'].numpy()[0,1,0])==214
    assert int(net.data['dsdv_trigger_rx'].numpy()[0])==2
    assert int(net.data['overflow'].numpy()[0])==0


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('decouple', [True,False])
def test_upstream_dsdv_mac_retry_exhaustion_does_not_poison_route(device,decouple):
    """UavNetSim Dsdv.penalize(packet) is a no-op. MAC drop is NOT DSDV purge."""
    sys.path.insert(0,str(UP))
    from routing.dsdv.dsdv import Dsdv
    x=Dsdv.__new__(Dsdv)
    assert x.penalize(SimpleNamespace(packet_id=500)) is None

    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=1,grid_w=2,q_cap=8,device=device,
        routing_profile='dsdv',cw_inclusive_upper=0,
        upstream_hello_jitter=True,decouple_wait_ack=decouple,
        enable_strongest_capture=True,
    )
    put(net,'hello_due',(0,0),NEVER_US)
    put(net,'hello_due',(0,1),NEVER_US)
    put(net,'dsdv_purge_due',(0,0),NEVER_US)
    put(net,'dsdv_purge_due',(0,1),NEVER_US)
    put(net,'route_hop',(0,0,1),1)
    put(net,'route_dist',(0,0,1),1)
    put(net,'route_seq',(0,0,1),2)
    put(net,'route_expiry',(0,0,1),NEVER_US)
    g=np.zeros((1,2,2),np.float32)
    g[0,0,1]=9.88096121e-9
    net.set_channel_gain(g)
    net.sense_batch(np.array([[0]],np.int32),np.array([[1]],np.int32),t_s=1)
    net.inject_compact3(np.array([[1]],np.int32),np.array([[[0.,0.]]],np.float32))
    net.step(duration_us=1_000_000,max_events=4096)
    assert int(net.data['stats_retry'].numpy()[0])==5
    assert int(net.data['stats_drop'].numpy()[0])==1
    assert int(net.data['route_hop'].numpy()[0,0,1])==1, (
        'Source DSDV.penalize() does not invalidate route upon ACK timeout')
    assert int(net.data['route_seq'].numpy()[0,0,1])==2
    assert int(net.data['overflow'].numpy()[0])==0


@pytest.mark.parametrize('device',DEVICES)
def test_uavnetsim_infinite_metric_receipt_refreshes_purge_clock(device):
    """Pinned DsdvRoutingTable.update_item(inf) stores cur_time. Warp must not
    set expiry=0, which would cause a false purge on every 500ms tick."""
    from types import SimpleNamespace
    sys.path.insert(0,str(UP))
    from routing.dsdv.dsdv_routing_table import DsdvRoutingTable
    env=SimpleNamespace(now=3_000_000)
    receiver=SimpleNamespace(identifier=1)
    sender=SimpleNamespace(identifier=0)
    table=DsdvRoutingTable(env,receiver)
    advertised=SimpleNamespace(
        src_drone=sender,
        routing_table={2:[2,float('inf'),9,env.now]},
    )
    table.update_item(advertised,env.now)
    assert table.table[2]==[0,float('inf'),9,3_000_000]
    net=make_net(device,radios=3)
    put(net,'now',(0,),3_000_000)
    put(net,'hello_dv_seq',(0,0,2),9)
    put(net,'hello_dv_dist',(0,0,2),127)
    from zhang_xue.gpu.kernels.routing_v312 import v312_inject_decoded_hello_test
    wp.launch(v312_inject_decoded_hello_test,dim=1,
              inputs=[net.state,net.dims,1,0],device=device)
    wp.synchronize_device(device)
    assert int(net.data['route_seq'].numpy()[0,1,2])==9
    assert int(net.data['route_dist'].numpy()[0,1,2])==127
    assert int(net.data['route_hop'].numpy()[0,1,2])==-1
    assert int(net.data['dsdv_last_nh'].numpy()[0,1,2])==0
    assert int(net.data['route_expiry'].numpy()[0,1,2])==3_000_000+ROUTE_TTL_US


@pytest.mark.parametrize('device',DEVICES)
def test_bounded_gpu_control_fifo_fails_closed_instead_of_silent_packet_loss(device):
    """Unlike original Python queue.Queue, Warp DSDV FIFO is finite.
    Prove fail-closed overflow and machine-readable loss accounting."""
    net=make_net(device,radios=2)
    put(net,'dsdv_ctrl_count',(0,0),DSDV_CTRL_CAP)
    put(net,'dsdv_ctrl_head',(0,0),0)
    put(net,'hello_pending',(0,0),1)
    put(net,'hello_due',(0,0),0)
    # This cannot enqueue a new periodic packet; source queue.Queue is
    # unbounded, so exact parity is mathematically impossible beyond capacity.
    net.step(duration_us=1,max_events=4096,check_host_guards=False)
    assert int(net.data['overflow'].numpy()[0])==1
    assert int(net.data['dsdv_control_lost'].numpy()[0])==1
    assert int(net.data['dsdv_ctrl_count'].numpy()[0,0])==DSDV_CTRL_CAP
