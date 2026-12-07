#!/usr/bin/env python3
"""Reproduce exact and unequal PHY/MAC packet traces against pinned UavNetSim.

Uses unmodified source mac/csma_ca.py, phy/channel.py and Drone.feed_packet,
with static routing as a controlled test harness. Routing DSDV origin parity
has its own tests/test_v315_dsdv_event_parity.py. No claim of whole equality.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import sys
import numpy as np
import warp as wp

ROOT=Path(__file__).resolve().parents[2]
for p in (ROOT,ROOT/'research/zhang_xue/src',ROOT/'tests'):
    if str(p) not in sys.path:sys.path.insert(0,str(p))

import test_v308_upstream_simpy_timeline_parity as oracle
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US


def put(net,name,index,value):
    a=net.data[name].numpy();a[index]=value
    wp.copy(net.data[name],wp.array(a,device=net.device,dtype=net.data[name].dtype))


def run_case(*,num_hops,device,stop_us=20_000,payload_bytes=20,seed_override=None):
    coords=[(100.0*i,0.,50.) for i in range(num_hops+1)]
    n=num_hops+1;dst=n-1
    if payload_bytes not in (20,508):
        raise ValueError('Controlled source DATA payload must be 20B or 508B')
    entries=(payload_bytes-12)//8
    # 1–3 hop controlled tests historically use all-first-zero source RNG.
    # At >=4 transmitters a single seed forcing all first draws to zero is
    # unnecessarily rare; align ACTUAL source random.Random draws instead.
    seed=(seed_override if seed_override is not None else
          (oracle.upstream_seed_for_slots({i:0 for i in range(num_hops)})
           if num_hops<=3 else 44))
    tables={i:{dst:i+1} for i in range(num_hops)}
    source=oracle.run_simpy_timeline(
        coords=coords,schedule=[{'src':0,'dst':dst,'next_hop':1,
         'pid':1,'payload_bytes':payload_bytes}],
        seed=seed,duration_us=stop_us,use_feed_packet=True,
        next_hop_tables=tables,
    )
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=num_hops,grid_w=2,q_cap=16,
        device=device,routing_profile='dsdv',
        cw_inclusive_upper=0,enable_strongest_capture=True,
        upstream_hello_jitter=True,overlap_weighted_sinr_optin=True,
        decouple_wait_ack=True,
    )
    # Only compare PHY/MAC here; disable background DSDV control and fix
    # the same deterministic routing/packet payload on both sides.
    for r in range(n):
        put(net,'hello_due',(0,r),NEVER_US)
        put(net,'dsdv_purge_due',(0,r),NEVER_US)
    gains=oracle.build_gain_matrix(coords)
    # IMPORTANT: original SimPy uses the SAME all-pairs A2A gains.
    # V315 mistakenly zeroed UAV0<->UAV2 only in Warp, so node0 could not
    # carrier-sense node2's MAC ACK and retried 130us prematurely.
    net.set_channel_gain(gains)
    for i in range(num_hops):
        put(net,'route_hop',(0,i,dst),i+1)
        put(net,'route_dist',(0,i,dst),dst-i)
        put(net,'route_seq',(0,i,dst),dst*2)
        put(net,'route_expiry',(0,i,dst),NEVER_US)
    oracle._inject_warp_packets(net,
        [{'radio':0,'dst':dst,'entries':entries,'pid':1}],
        rng_overrides={
            i:oracle.warp_rng_preimage(
                (lambda r:r.randint(0,30))(random.Random(i+seed+5)),
                inclusive=False,
                second_slot=(lambda r:(r.randint(0,30),r.randint(0,62))[1])
                    (random.Random(i+seed+5)),
                third_slot=(lambda r:(r.randint(0,30),r.randint(0,62),r.randint(0,126))[2])
                    (random.Random(i+seed+5)) if num_hops>=3 else None,
            )
            for i in range(num_hops)
        })
    warp=oracle._trace_warp_events(net,stop_time_us=stop_us)
    source_data=[{'src':x['source'],'start_us':round(x['time_us']),
       'end_us':round(x['time_us']+x['duration_us'])}
       for x in source['data_tx']]
    source_ack=[{'src':x['source'],'start_us':round(x['time_us']),
       'end_us':round(x['time_us']+x['duration_us'])}
       for x in source['ack_tx']]
    warp_data=[{'src':x['radio'],'start_us':x['time_us'],
       'end_us':x['deadline_us']} for x in warp['tx_starts'] if x['state']=='TX']
    warp_ack=[{'src':x['radio'],'start_us':x['time_us'],
       'end_us':x['deadline_us']} for x in warp['tx_starts'] if x['state']=='TX_ACK']
    source_failed_ack=[
        {'time_us':round(x['time_us']),'source':x.get('source'),
         'destination':x.get('destination'),'sinr_db':x.get('sinr_db'),
         'reason':x.get('reason')}
        for x in source['events']
        if x['type']=='packet_rx_failed' and x.get('packet_type')=='AckPacket'
    ]
    def self_tx_overlap_us(data,acks):
        # SOURCE events are simultaneous same-radio PHY transmissions, if
        # Dsdv.packet_reception sends ACK directly while MAC sends DATA.
        overlap=0
        for a in acks:
            for d in data:
                if a['src']==d['src']:
                    overlap+=max(0,min(a['end_us'],d['end_us'])-
                                max(a['start_us'],d['start_us']))
        return overlap
    source_overlapping_same_radio=self_tx_overlap_us(source_data,source_ack)
    warp_overlapping_same_radio=self_tx_overlap_us(warp_data,warp_ack)
    return {
        'hops':num_hops,'payload_bytes':payload_bytes,'seed':seed,
        'original_mac':'UavNetSim CsmaCa + Channel + Drone.feed_packet + controlled next-hop',
        'warp_mac':'single channel DSDV Warp; control HELLO suppressed for PHY/MAC isolation',
        'data_tx_source':source_data,'data_tx_warp':warp_data,
        'ack_tx_source':source_ack,'ack_tx_warp':warp_ack,
        'source_failed_ack':source_failed_ack,
        'source_mac_ack_timeout_us':[
            round(t) for t,msg in source['mac_logs'] if 'ACK timeout' in msg],
        'source_same_radio_ack_data_overlap_us':source_overlapping_same_radio,
        'warp_same_radio_ack_data_overlap_us':warp_overlapping_same_radio,
        'warp_direct_ack_phy_success':int(net.data['source_direct_ack_phy_ok'].numpy()[0]),
        'warp_direct_ack_phy_fail':int(net.data['source_direct_ack_phy_fail'].numpy()[0]),
        'warp_direct_ack_last_sinr_db':[
            float(v) for v in net.data['source_direct_ack_last_sinr_db'].numpy()[0]],
        'warp_overflow_at_stop':int(net.data['overflow'].numpy()[0]),
        'source_unique_delivered':source['delivered_unique'],
        'warp_unique_delivered':warp['ending_stats']['stats_gcs'],
        'data_trace_exact':source_data==warp_data,
        'ack_trace_exact':source_ack==warp_ack,
        'explanation':(
          'V316 Warp DSDV mirrors upstream direct PHY ACK separately from MAC '
          'channel resource, reproducing original source same-node DATA/ACK '
          'overlap, first failed 2.215dB ACK, retransmissions, shared per-packet '
          'attempt counts and source feed_packet vs wait_ack coroutine phases. '
          'Controlled backoff draws are aligned by test preimages, not general '
          'Python Random == GPU SplitMix64 equivalence. Some larger 508B '
          '1-6hop controlled 20B/508B packet traces are verified separately; '
          'this does not prove arbitrary dynamic DSDV/PHY/MAC event parity.'
        ),
    }


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args(argv)
    cases={str(h):run_case(num_hops=h,device=a.device,stop_us=60_000)
           for h in range(1,7)}
    controlled_equal=all(
        c['data_trace_exact'] and c['ack_trace_exact'] and
        c['source_unique_delivered']==c['warp_unique_delivered']
        for c in cases.values()
    )
    report={'upstream_source_commit':'c2703f24eb58cdb557a5f67ded5c7b0368a964ed',
      'device':a.device,'single_hop':cases['1'],'two_hop':cases['2'],
      'controlled_hop_traces':cases,
      'all_six_controlled_hop_traces_exact':controlled_equal,
      'whole_source_packet_trace_equal':False,
      'whole_source_packet_trace_equivalence_proven':False,
      'scope':'1–6 hop fixed A2A static routing with identical MAC-backoff draws. '
              'Not arbitrary multi-flow/mobility/DSDV/DS/GCS event equivalence.'}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print('CONTROLLED_HOPS_1_TO_6_EXACT',controlled_equal,
          'FULL_UNRESTRICTED_PARITY_PROVEN',False,
          'REPORT',a.output)
    if not controlled_equal:
        return 2
    return 0


if __name__=='__main__':
    raise SystemExit(main(sys.argv[1:]))
