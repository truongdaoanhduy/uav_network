"""V312 port parity: original UavNetSim Greedy and DSDV routing tables -> Warp.

Original repo is imported as oracle; no reimplementation of DSDV/Greedy
decision logic is used in EXPECTED outputs.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT/'third_party/UavNetSim'

try:
    import warp as wp
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    from zhang_xue.gpu.kernels.routing_v312 import v312_inject_decoded_hello_test, _v312_hello_due
except ImportError:
    wp = None

DEVICES = ['cpu'] + (['cuda:0'] if wp is not None and wp.is_cuda_available() else [])


def _net(mode, device):
    return WarpCompressedRadioNetworkV67(
        num_envs=1, num_uavs=2, grid_w=2,
        q_cap=4, device=device, routing_profile=mode,
        cw_inclusive_upper=0, enable_strongest_capture=True,
        upstream_hello_jitter=True,
    )


def _set(net, key, index, value):
    arr=net.data[key].numpy()
    arr[index]=value
    wp.copy(net.data[key],wp.array(arr,device=net.device,dtype=net.data[key].dtype))


def _hello(net, rx, tx):
    wp.launch(v312_inject_decoded_hello_test,dim=1,inputs=[net.state,net.dims,rx,tx],device=net.device)
    wp.synchronize_device(net.device)


@pytest.mark.parametrize('device',DEVICES)
def test_dsdv_real_source_seq_and_route_metric(device):
    sys.path.insert(0,str(UPSTREAM))
    from routing.dsdv.dsdv_routing_table import DsdvRoutingTable

    net=_net('dsdv',device)
    assert net.dims.route_mode==2
    seq=net.data['route_seq'].numpy()
    assert int(seq[0,0,0]) == 0
    assert int(seq[0,1,1]) == 2
    assert int(seq[0,0,2]) == -1

    env=SimpleNamespace(now=100)
    me=SimpleNamespace(identifier=0)
    remote=SimpleNamespace(identifier=1)
    orig=DsdvRoutingTable(env,me)

    # Source packet dictionary structure: dst: [next hop, metric, seq, time].
    cases=[(2,22),(3,22),(1,24),(1,23),(127,25)]
    for metric,advertised_seq in cases:
        packet=SimpleNamespace(
            src_drone=remote,
            routing_table={2:[2,metric,advertised_seq,env.now]},
        )
        orig.update_item(packet,env.now)
        _set(net,'hello_dv_seq',(0,1,2),advertised_seq)
        _set(net,'hello_dv_dist',(0,1,2),metric)
        _set(net,'now',(0,),env.now)
        _hello(net,0,1)
        result=net.data['route_seq'].numpy()[0,0,2]
        assert int(result)==int(orig.table[2][2]),(metric,advertised_seq,result,orig.table[2])
        candidate_metric=int(net.data['route_dist'].numpy()[0,0,2])
        if orig.table[2][1]==float('inf') or orig.table[2][1]>net.dims.max_hops:
            assert int(net.data['route_hop'].numpy()[0,0,2])==-1
        else:
            assert candidate_metric==int(orig.table[2][1])
            assert int(net.data['route_hop'].numpy()[0,0,2])==1
        env.now += 100


@pytest.mark.parametrize('device', DEVICES)
def test_dsdv_reject_older_sequence_even_with_better_metric(device):
    net=_net('dsdv',device)
    _set(net,'hello_dv_seq',(0,1,2),18)
    _set(net,'hello_dv_dist',(0,1,2),2)
    _hello(net,0,1)
    assert int(net.data['route_dist'].numpy()[0,0,2])==3
    _set(net,'hello_dv_seq',(0,1,2),16)
    _set(net,'hello_dv_dist',(0,1,2),0)
    _hello(net,0,1)
    assert int(net.data['route_dist'].numpy()[0,0,2])==3


@pytest.mark.parametrize('device', DEVICES)
def test_greedy_best_neighbor_original_uavnetsim(device):
    sys.path.insert(0,str(UPSTREAM))
    from routing.greedy.greedy_neighbor_table import GreedyNeighborTable

    net=_net('greedy',device)
    # RX node0 = x=0; TX1 = x=100; destination node2 = x=210.
    xyz=np.array([[[0,0,50],[100,0,50],[210,0,50]]],dtype=np.float32)
    wp.copy(net.data['route_xyz'],wp.array(xyz,dtype=wp.float32,device=device))
    _set(net,'hello_active_at_us',(0,1),1000)
    for k in range(3):
        _set(net,'hello_active_xyz',(0,1,k),xyz[0,1,k])
    _set(net,'now',(0,),2000)
    _hello(net,0,1)

    orig=GreedyNeighborTable(SimpleNamespace(now=2000),SimpleNamespace(identifier=0))
    orig.table[1]=[[float(x) for x in xyz[0,1]],2000]
    chosen=orig.best_neighbor(
        SimpleNamespace(identifier=0,coords=[float(x) for x in xyz[0,0]]),
        SimpleNamespace(identifier=2,coords=[float(x) for x in xyz[0,2]]),
    )
    assert chosen==1
    assert int(net.data['route_hop'].numpy()[0,0,2])==chosen
    assert int(net.data['hello_rx_at_us'].numpy()[0,0,1])==2000  # D4-11: RX-end

    # If destination moves to sender side, Greedy keeps local minimum => no route.
    xyz[0,2,0]=-100.0
    wp.copy(net.data['route_xyz'],wp.array(xyz,dtype=wp.float32,device=device))
    assert orig.best_neighbor(
        SimpleNamespace(identifier=0,coords=[0.,0.,50.]),
        SimpleNamespace(identifier=2,coords=[-100.,0.,50.]),
    )==0
    _hello(net,0,1)
    assert int(net.data['route_hop'].numpy()[0,0,2])==-1


@pytest.mark.parametrize('device',DEVICES)
def test_legacy_default_no_route_seq_or_routing_mode(device):
    net=WarpCompressedRadioNetworkV67(num_envs=1,num_uavs=2,grid_w=2,
                                      q_cap=4,device=device)
    assert net.dims.route_mode==0
    assert np.all(net.data['route_seq'].numpy()[0,0,1:] == -1)


def test_v312_launcher_guards_and_inherits_source():
    from scripts.gpu.run_v312_uavnetsim_routing_a2a import build_command
    for mode in ('greedy','dsdv'):
        cmd=build_command(['--routing',mode,'--algorithm','matd3',
                           '--envs','2','--steps','2','--output','/tmp/v312.json'])
        assert cmd[2:4]==['--v312-upstream-routing',mode]
        assert '--v311-uavnetsim-single-source' in cmd
    with pytest.raises(ValueError):
        build_command(['--routing','greedy','--v312-upstream-routing','dsdv'])


def test_source_uses_a2a_and_sionna_is_not_forced():
    from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE
    assert SOURCE['a2a_los_model']=='free_space'
    assert SOURCE['a2a_nlos_model']=='urban'
    assert SOURCE['default_channel_mode']=='online'  # upstream default != selected A2A


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('mode',('greedy','dsdv'))
def test_v312_real_phy_multihop_data_arrival_and_pdr(device,mode):
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=2,grid_w=2,q_cap=16,device=device,
        routing_profile=mode,cw_inclusive_upper=0,enable_strongest_capture=True,
        upstream_hello_jitter=True,overlap_weighted_sinr_optin=True,
        decouple_wait_ack=True,pdr_cohort_v308_optin=True)
    net.dims.enable_pdr_audit=1
    # Physical graph 0--1--GCS2; no 0--GCS2 direct link.
    x=np.array([[[0.,0.,50.],[100.,0.,50.],[200.,0.,50.]]],dtype=np.float32)
    wp.copy(net.data['route_xyz'],wp.array(x,dtype=wp.float32,device=device))
    gains=np.zeros((1,3,3),np.float32)
    for i,j in ((0,1),(1,2)):
        gains[0,i,j]=gains[0,j,i]=9.88096121e-9
    net.set_channel_gain(gains)
    for _ in range(3):
        net.step(duration_us=1_000_000,max_events=4096)
    assert int(net.data['route_hop'].numpy()[0,0,2])==1

    net.sense_batch(np.array([[0,-1]],np.int32),
                    np.array([[1,0]],np.int32),t_s=3)
    # Compact-3: 1 means send GCS, 0 means silent.
    net.inject_compact3(np.array([[1,0]],np.int32),
                        np.array([[[0,0],[100,0]]],np.float32))
    assert int(net.data['pdr_gcs_offered'].numpy()[0])==1
    for _ in range(4):
        net.step(duration_us=1_000_000,max_events=4096)
    assert int(net.data['overflow'].numpy()[0])==0
    assert int(net.data['stats_gcs'].numpy()[0])==1
    assert int(net.data['pdr_gcs_received'].numpy()[0])==1
    assert int(net.data['stats_gcs_delivery_bits_v312'].numpy()[0])==624
    assert int(net.data['stats_gcs_hops_v312'].numpy()[0])==2
    result=net.uavnetsim_metrics_v312()
    row=result['rows'][0]
    assert row['pdr_percent_at_cutoff']==100.0
    assert row['mean_e2e_delay_ms']>0.0
    assert row['window_goodput_kbps']>0.0
    assert row['average_forward_hops']==2.0
    assert not row['cohort_invalid']
    assert row['pdr_matured_at_cutoff']  # delivered packet is resolved even before its TTL expires


@pytest.mark.parametrize('device',DEVICES)
def test_dsdv_lost_link_expires_and_poisons_routes(device):
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=2,grid_w=2,q_cap=8,device=device,routing_profile='dsdv',
        cw_inclusive_upper=0,enable_strongest_capture=True,upstream_hello_jitter=True)
    g=np.zeros((1,3,3),np.float32)
    for i,j in ((0,1),(1,2)):g[0,i,j]=g[0,j,i]=9.88096121e-9
    net.set_channel_gain(g)
    # The source DSDV starts all HELLO coroutines at time zero. A shared
    # 802.11b channel can lose initial control broadcasts; allow the second
    # periodic update to form the two-hop route before testing expiration.
    for _ in range(2):
        net.step(duration_us=1_000_000,max_events=4096)
    assert int(net.data['route_hop'].numpy()[0,0,2])==1
    initial_seq=int(net.data['route_seq'].numpy()[0,0,2])
    g[:,0,1]=0
    g[:,1,0]=0
    net.set_channel_gain(g)
    for _ in range(4):net.step(duration_us=1_000_000,max_events=4096)
    # Original DSDV 'purge' makes routes via disconnected next-hop invalid.
    assert int(net.data['route_hop'].numpy()[0,0,2])==-1
    assert int(net.data['route_seq'].numpy()[0,0,2])>=initial_seq+1


@pytest.mark.skipif(wp is None or not wp.is_cuda_available(),
                    reason='CUDA needed for CPU/CUDA packet-event parity')
@pytest.mark.parametrize('mode',('greedy','dsdv'))
def test_v312_cpu_cuda_same_seed_real_packet_event_parity(mode):
    def replay(device):
        n=WarpCompressedRadioNetworkV67(
            num_envs=1,num_uavs=2,grid_w=2,q_cap=16,
            device=device,seed=44,routing_profile=mode,
            cw_inclusive_upper=0,enable_strongest_capture=True,
            upstream_hello_jitter=True,overlap_weighted_sinr_optin=True,
            decouple_wait_ack=True,pdr_cohort_v308_optin=True,
        )
        n.dims.enable_pdr_audit=1
        xyz=np.array([[[0,0,50],[100,0,50],[200,0,50]]],np.float32)
        wp.copy(n.data['route_xyz'],wp.array(xyz,device=device))
        gain=np.zeros((1,3,3),np.float32)
        for i,j in ((0,1),(1,2)):
            gain[0,i,j]=gain[0,j,i]=9.88096121e-9
        n.set_channel_gain(gain)
        for _ in range(3):n.step(duration_us=1_000_000,max_events=4096)
        n.sense_batch(np.array([[0,-1]],np.int32),
                      np.array([[1,0]],np.int32),t_s=3)
        n.inject_compact3(np.array([[1,0]],np.int32),
                          np.array([[[0,0],[100,0]]],np.float32))
        for _ in range(4):n.step(duration_us=1_000_000,max_events=4096)
        return {k:n.data[k].numpy().copy() for k in (
            'route_hop','route_dist','route_seq','stats_gcs','stats_peer',
            'stats_mac_ack','stats_retry','stats_drop',
            'stats_gcs_delivery_delay_us_v312','stats_gcs_delivery_bits_v312',
            'pdr_gcs_offered','pdr_gcs_received','q_count','overflow',
        )}
    a,b=replay('cpu'),replay('cuda:0')
    for k in a:
        assert np.array_equal(a[k],b[k]),(mode,k,a[k],b[k])


@pytest.mark.parametrize('device',DEVICES)
def test_v312_source_retry_counts_ttl_and_suppresses_ack_after_limit(device):
    """Match source mac/csma_ca.py + entities/drone.py TTL-per-attempt semantics.

    For 2 nodes MAX_TTL=3: receiver accepts attempts 1,2 and drops 3,4,5
    without sending further ACKs. Reverse PHY is disabled to force retry.
    """
    from zhang_xue.gpu.state_v67 import NEVER_US
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=1,grid_w=2,q_cap=8,device=device,
        routing_profile='dsdv',cw_inclusive_upper=0,
        upstream_hello_jitter=True,decouple_wait_ack=True,
        enable_strongest_capture=True,
    )
    net.dims.enable_pdr_audit=1
    # Silence HELLO to isolate five MAC DATA attempts.
    _set(net,'hello_due',(0,0),NEVER_US)
    _set(net,'hello_due',(0,1),NEVER_US)
    _set(net,'route_hop',(0,0,1),1)
    _set(net,'route_dist',(0,0,1),1)
    _set(net,'route_seq',(0,0,1),2)
    _set(net,'route_expiry',(0,0,1),NEVER_US)
    gain=np.zeros((1,2,2),np.float32)
    gain[0,0,1]=9.88096121e-9  # forward only; no ACK return link
    net.set_channel_gain(gain)
    net.sense_batch(np.array([[0]],np.int32),np.array([[1]],np.int32),t_s=1)
    net.inject_compact3(np.array([[1]],np.int32),
                        np.array([[[0.,0.]]],np.float32))
    assert int(net.data['q_count'].numpy()[0,0])==1
    net.step(duration_us=1_000_000,max_events=4096)
    assert int(net.data['stats_gcs'].numpy()[0])==1
    assert int(net.data['stats_retry'].numpy()[0])==5
    assert int(net.data['stats_ttl'].numpy()[0])==3
    assert int(net.data['tx_airtime'].numpy()[0,1])==240
    assert int(net.data['overflow'].numpy()[0])==0


def test_v312_routing_source_contract_pin_and_provenance():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from scripts.gpu.v311_uavnetsim_single_source import apply_v311_source_defaults
    from scripts.gpu.v312_uavnetsim_routing_contract import (
        ROUTING_SOURCE_FILES, verify_v312_routing_source,
    )
    for mode in ('greedy','dsdv'):
        params=GPUWorldV80Params.from_yaml(
            ROOT/'research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml',
            envs=1,device='cpu',seed=44,
            **apply_v311_source_defaults(),routing_profile=mode,
        )
        c=verify_v312_routing_source(ROOT,params)
        assert c['status']=='V312_PINNED_ROUTING_SOURCE_PASS'
        assert c['effective_routing']==mode
        assert set(c['original_routing_source_sha256'])==set(ROUTING_SOURCE_FILES)
        assert not c['full_uavnetsim_equivalence_proven']
