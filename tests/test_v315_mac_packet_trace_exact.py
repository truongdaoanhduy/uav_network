"""Exact equal-event trace on a controlled PHY/MAC subset of pinned UavNetSim.

Uses the original CsmaCa/Channel/Greedy reception unmodified. Both backoff
draws are forced to zero to eliminate unrelated Python Random vs SplitMix64
RNG-stream mismatch. Source DATA payload and Warp DATA frame airtime match.
This is an exact 1-hop test, NOT a claim of 100% all-trace equivalence.
"""
from __future__ import annotations
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).parent))
import test_v308_upstream_simpy_timeline_parity as oracle


@pytest.mark.parametrize('device', oracle.DEVICES)
@pytest.mark.parametrize('entries,payload_bytes,airtime',[(1,20,312),(62,508,2264)])
def test_true_source_vs_warp_exact_packet_start_end_ack(device,entries,payload_bytes,airtime):
    coords=[(0.,0.,50.),(100.,0.,50.)]
    seed=oracle.upstream_seed_for_slots({0:0})
    sim=oracle.run_simpy_timeline(
        coords=coords,schedule=[{'src':0,'dst':1,'next_hop':1,
                                'pid':1,'payload_bytes':payload_bytes}],
        seed=seed,duration_us=10000,use_feed_packet=False)
    net=oracle._make_warp_net(num_uavs=1,coords=coords,
                              device=device,routes={(0,1):(1,1)})
    oracle._inject_warp_packets(net,
        [{'radio':0,'dst':1,'entries':entries,'pid':1}],
        rng_overrides={0:oracle.warp_rng_preimage(0,inclusive=False)})
    wt=oracle._trace_warp_events(net,stop_time_us=10000)
    data=next(e for e in wt['tx_starts'] if e['state']=='TX')
    ack=next(e for e in wt['tx_starts'] if e['state']=='TX_ACK')
    assert int(sim['data_tx'][0]['time_us'])==data['time_us']==50
    assert int(sim['data_rx'][0]['time_us'])==data['deadline_us']==50+airtime
    assert int(sim['ack_tx'][0]['time_us'])==ack['time_us']==50+airtime+10
    assert int(sim['ack_rx'][0]['time_us'])==ack['deadline_us']==50+airtime+10+120
    assert sim['delivered_unique']==wt['ending_stats']['stats_gcs']==1
    assert wt['ending_stats']['stats_retry']==0
    assert wt['ending_stats']['overflow']==0


@pytest.mark.parametrize('device',oracle.DEVICES)
def test_source_feed_packet_10us_poll_first_data_tx_matches_dsdv_warp(device):
    """Original Drone.feed_packet polls 10us before passing DATA to MAC. The
    V308 direct packet_coming control intentionally bypassed this timing."""
    import numpy as np
    import warp as wp
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    from zhang_xue.gpu.state_v67 import NEVER_US
    coords=[(0.,0.,50.),(100.,0.,50.)]
    seed=oracle.upstream_seed_for_slots({0:0})
    sim=oracle.run_simpy_timeline(
        coords=coords,schedule=[{'src':0,'dst':1,'next_hop':1,'pid':1,'payload_bytes':20}],
        seed=seed,duration_us=10000,use_feed_packet=True,
        next_hop_tables={0:{1:1}})
    assert int(sim['data_tx'][0]['time_us'])==60
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=1,grid_w=2,q_cap=8,device=device,
        routing_profile='dsdv',cw_inclusive_upper=0,enable_strongest_capture=True,
        decouple_wait_ack=True,overlap_weighted_sinr_optin=True,
        upstream_hello_jitter=True)
    for r in range(2):
        for name in ('hello_due','dsdv_purge_due'):
            v=net.data[name].numpy()
            v[0,r]=NEVER_US
            wp.copy(net.data[name],wp.array(v,device=device,dtype=net.data[name].dtype))
    g=oracle.build_gain_matrix(coords)
    net.set_channel_gain(g)
    for key,values in (
        ('route_hop',1),('route_dist',1),('route_seq',2),('route_expiry',NEVER_US),
    ):
        a=net.data[key].numpy()
        a[0,0,1]=values
        wp.copy(net.data[key],wp.array(a,device=device,dtype=net.data[key].dtype))
    oracle._inject_warp_packets(net,
        [{'radio':0,'dst':1,'entries':1,'pid':1}],
        rng_overrides={0:oracle.warp_rng_preimage(0,inclusive=False)})
    wt=oracle._trace_warp_events(net,stop_time_us=10000)
    first=next(e for e in wt['tx_starts'] if e['state']=='TX')
    assert first['time_us']==int(sim['data_tx'][0]['time_us'])==60



@pytest.mark.parametrize('device',oracle.DEVICES)
def test_original_two_hop_source_ack_data_overlap_now_matched_by_warp(device):
    """Permanent evidence of a REAL non-equivalence, not an assumed mismatch.

    Original source Dsdv/Greedy packet_reception sends ACK through Phy directly,
    bypassing the CSMA MAC resource. At node1 forwarding starts 430us inside
    node1's own ACK (382..502us), causing ACK reception failure at node0.
    V316 reproduces this exact source behavior in DSDV, including sidecar
    direct ACK, self-interference, lost ACK and retransmissions.
    """
    from scripts.gpu.audit_v315_mac_traces import run_case
    comparison=run_case(num_hops=2,device=device)
    assert comparison['source_same_radio_ack_data_overlap_us']==72
    assert comparison['warp_same_radio_ack_data_overlap_us']==72
    failed=comparison['source_failed_ack']
    assert len(failed)>=1
    assert failed[0]['time_us']==502
    assert failed[0]['source']==1
    assert failed[0]['destination']==0
    assert failed[0]['reason']=='sinr_below_threshold'
    assert failed[0]['sinr_db']==pytest.approx(2.2152731265,abs=1e-5)
    assert comparison['source_mac_ack_timeout_us'][0]==552
    assert [x['start_us'] for x in comparison['data_tx_source']]==[60,430,1282,1892]
    assert [x['start_us'] for x in comparison['data_tx_warp']]==[60,430,1282,1892]
    assert comparison['source_unique_delivered']==comparison['warp_unique_delivered']==1
    assert comparison['data_trace_exact'] and comparison['ack_trace_exact']
