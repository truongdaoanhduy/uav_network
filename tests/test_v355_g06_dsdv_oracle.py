"""G06: Real upstream DSDV table oracle vs actual Warp DSDV kernels (CPU).

These tests deliberately cover cases beyond the old happy-path and do not
alter source DSDV semantics to suit the project.
"""
from zhang_xue.gpu.network_view_v411_v315_purge_dsdv import NV411_v315_purge_dsdv_0,NV411_v315_purge_dsdv_1
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
import warp as wp

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM=ROOT/'third_party/UavNetSim'
sys.path.insert(0,str(UPSTREAM))
from routing.dsdv.dsdv_routing_table import DsdvRoutingTable
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67, SimDimsV67, ROUTE_TTL_US, NEVER_US,
)
from zhang_xue.gpu.kernels.routing_v312 import (
    v312_inject_decoded_hello_test, _v315_purge_dsdv,
)


def _net():
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=2,grid_w=2,q_cap=8,device='cpu',
        seed=44,routing_profile='dsdv',source_multichannel=True)
    for r in range(3):
        wp.to_torch(net.data['hello_due'])[0,r]=NEVER_US
    return net


@pytest.mark.parametrize('initial,offered_seq,offered_metric',[
    (None,2,1),             # New destination learned via sender1.
    ((1,3,4),4,2),         # Equal sequence + source advertised_metric<stored.
    ((1,3,4),4,4),         # Equal sequence but no improvement: preserve route.
    ((1,2,8),7,1),         # Stale sequence ignored, even with better metric.
    ((1,2,3),4,127),       # Newer poison/infinity carries sequence forward.
    ((1,4,4),5,5),         # Newer seq wins even if metric becomes worse.
])
def test_original_dsdv_update_matches_warp_seq_metric_and_next_hop(
    initial,offered_seq,offered_metric):
    net=_net()
    time_us=1000
    wp.to_torch(net.data['now'])[0]=time_us
    sender=SimpleNamespace(identifier=1)
    source_env=SimpleNamespace(now=time_us)
    source_receiver=SimpleNamespace(identifier=0)
    source_table=DsdvRoutingTable(source_env,source_receiver)
    if initial is not None:
        hop,metric,seq=initial
        source_table.table[2]=[hop,metric,seq,500]
        wp.to_torch(net.data['route_hop'])[0,0,2]=hop
        wp.to_torch(net.data['route_dist'])[0,0,2]=metric
        wp.to_torch(net.data['route_seq'])[0,0,2]=seq
        wp.to_torch(net.data['route_expiry'])[0,0,2]=500+ROUTE_TTL_US
    advertised_inf=offered_metric==127
    advertised=float('inf') if advertised_inf else offered_metric
    source_packet=SimpleNamespace(src_drone=sender,routing_table={2:[2,advertised,offered_seq,0]})
    source_table.update_item(source_packet,time_us)
    wp.to_torch(net.data['hello_dv_seq'])[0,1,2]=offered_seq
    wp.to_torch(net.data['hello_dv_dist'])[0,1,2]=offered_metric
    wp.launch(v312_inject_decoded_hello_test,dim=1,
              inputs=[net.state,net.dims,0,1],device='cpu')
    expected=source_table.table[2]
    got_seq=int(net.data['route_seq'].numpy()[0,0,2])
    got_dist=int(net.data['route_dist'].numpy()[0,0,2])
    got_hop=int(net.data['route_hop'].numpy()[0,0,2])
    got_exp=int(net.data['route_expiry'].numpy()[0,0,2])
    assert got_seq==expected[2]
    if expected[1]==float('inf'):
        assert got_dist==127 and got_hop==-1
    else:
        assert (got_dist,got_hop)==(int(expected[1]),int(expected[0]))
    assert got_exp==int(expected[3])+ROUTE_TTL_US
    assert int(net.data['overflow'].numpy()[0])==0


@wp.kernel
def _trigger_purge_at(s:NetworkBuffersV67,d:SimDimsV67,time_us:int):
    e=wp.tid()
    s.now[e]=time_us
    _v315_purge_dsdv(NV411_v315_purge_dsdv_0(dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_last_nh=s.dsdv_last_nh,dsdv_trigger_generated=s.dsdv_trigger_generated,hello_pending=s.hello_pending,hello_rng=s.hello_rng,next_pid=s.next_pid,overflow=s.overflow,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop),NV411_v315_purge_dsdv_1(route_mask=s.route_mask,route_seq=s.route_seq,stats_control_generated_v312=s.stats_control_generated_v312,tx_arrival_next=s.tx_arrival_next),d,e,0,time_us)


@pytest.mark.parametrize('time_offset,should_expire',[(0,False),(1,True)])
def test_dsdv_expiry_strictly_after_deadline_matches_original(time_offset,should_expire):
    net=_net()
    source_env=SimpleNamespace(now=0)
    source_receiver=SimpleNamespace(identifier=0)
    source_table=DsdvRoutingTable(source_env,source_receiver)
    source_table.table[1]=[1,1,2,0]
    source_table.table[2]=[1,2,2,0]
    for dst,metric in ((1,1),(2,2)):
        wp.to_torch(net.data['route_hop'])[0,0,dst]=1
        wp.to_torch(net.data['dsdv_last_nh'])[0,0,dst]=1
        wp.to_torch(net.data['route_dist'])[0,0,dst]=metric
        wp.to_torch(net.data['route_seq'])[0,0,dst]=2
        wp.to_torch(net.data['route_expiry'])[0,0,dst]=ROUTE_TTL_US
    time_us=ROUTE_TTL_US+time_offset
    source_env.now=time_us
    source_changed=source_table.purge()
    wp.launch(_trigger_purge_at,dim=1,
        inputs=[net.state,net.dims,time_us],device='cpu')
    assert source_changed==int(should_expire)
    assert int(net.data['dsdv_trigger_generated'].numpy()[0])==int(should_expire)
    for dst in (1,2):
        orig=source_table.table[dst]
        assert int(net.data['route_seq'].numpy()[0,0,dst])==orig[2]
        if should_expire:
            assert orig[1]==float('inf')
            assert int(net.data['route_hop'].numpy()[0,0,dst])==-1
            assert int(net.data['route_dist'].numpy()[0,0,dst])==127
        else:
            assert int(net.data['route_hop'].numpy()[0,0,dst])==1
    assert int(net.data['overflow'].numpy()[0])==0
