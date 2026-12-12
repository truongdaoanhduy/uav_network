"""Finite permutation/differential test of simultaneous UavNetSim vs Warp PHY events.

SimPy is FIFO for equal-time events, so permutation-invariant semantics are NOT
assumed in general. Here only a physically valid same-time two-source capture
invariant is asserted, across sender labeling, injection order, CW slots and
path strengths. Results outside this finite family remain unproven.
"""
from __future__ import annotations
import pytest
from tests.test_v308_upstream_simpy_timeline_parity import (
    run_simpy_timeline, upstream_seed_for_slots, _make_warp_net,
    _inject_warp_packets, _trace_warp_events, warp_rng_preimage)

@pytest.mark.parametrize('slot',[0,1,2,3,7])
@pytest.mark.parametrize('strong_idx',[0,1])
@pytest.mark.parametrize('inject_reverse',[False,True])
@pytest.mark.parametrize('equal_power',[False,True])
def test_simpy_warp_same_timestamp_capture_permutations(slot,strong_idx,inject_reverse,equal_power):
    # GCS always radio 2; both source packets are exactly same duration/time.
    coords=[(100.,0.,50.),(100.,0.,50.),(0.,0.,50.)]
    if not equal_power:coords[1-strong_idx]=(300.,0.,50.)
    order=([1,0] if inject_reverse else [0,1])
    schedule=[{'src':i,'dst':2,'next_hop':2,'pid':i+1,'payload_bytes':20} for i in order]
    sim=run_simpy_timeline(coords=coords,schedule=schedule,
        seed=upstream_seed_for_slots({0:slot,1:slot}),duration_us=5000)
    first_time=50+20*slot
    assert {int(x['source']) for x in sim['data_tx'] if abs(x['time_us']-first_time)<1e-6}=={0,1}
    sim_rx=[x for x in sim['data_rx'] if x['destination']==2 and abs(x['time_us']-(first_time+312))<1e-6]
    warp=_make_warp_net(num_uavs=2,coords=coords,device='cpu',enable_strongest_capture=True,
                        routes={(0,2):(2,1),(1,2):(2,1)})
    _inject_warp_packets(warp,[{'radio':i,'dst':2,'entries':1,'pid':i+1} for i in order],
                         rng_overrides={0:warp_rng_preimage(slot,inclusive=False,second_slot=38),
                                        1:warp_rng_preimage(slot,inclusive=False,second_slot=59)})
    trace=_trace_warp_events(warp,stop_time_us=first_time+320)
    warp_starts=[x for x in trace['tx_starts'] if x['time_us']==first_time and x['state']=='TX']
    assert {x['radio'] for x in warp_starts}=={0,1}
    warp_delivered=[r for r in trace['timeline'] if r['time_us']==first_time+312]
    assert len(warp_delivered)==1
    actual=int(warp_delivered[0]['stats']['stats_gcs'])
    assert actual==len(sim_rx)==(0 if equal_power else 1),dict(slot=slot,strong=strong_idx,
                         equal=equal_power,sim_rx=sim_rx,actual=actual)
    if not equal_power:assert int(sim_rx[0]['source'])==strong_idx

from itertools import permutations

@pytest.mark.parametrize('slot',[0,2])
@pytest.mark.parametrize('power_strong_idx',[0,1,2])
@pytest.mark.parametrize('order',list(permutations([0,1,2])))
def test_exhaustive_three_sender_injection_order_vs_simpy(slot,power_strong_idx,order):
    coords=[(340.,0.,50.) for _ in range(3)]+[(0.,0.,50.)]
    coords[power_strong_idx]=(80.,0.,50.)
    schedule=[{'src':i,'dst':3,'next_hop':3,'pid':i+1,'payload_bytes':20} for i in order]
    sim=run_simpy_timeline(coords=coords,schedule=schedule,
        seed=upstream_seed_for_slots({0:slot,1:slot,2:slot}),duration_us=2500)
    started=50+20*slot
    sim_received=[x for x in sim['data_rx'] if x['destination']==3
                  and abs(x['time_us']-(started+312))<1e-6]
    net=_make_warp_net(num_uavs=3,coords=coords,device='cpu',enable_strongest_capture=True,
        routes={(i,3):(3,1) for i in range(3)})
    _inject_warp_packets(net,[{'radio':i,'dst':3,'entries':1,'pid':i+1} for i in order],
      rng_overrides={i:warp_rng_preimage(slot,inclusive=False) for i in range(3)})
    tr=_trace_warp_events(net,stop_time_us=started+320)
    start_ids={x['radio'] for x in tr['tx_starts'] if x['time_us']==started and x['state']=='TX'}
    observed=[x for x in tr['timeline'] if x['time_us']==started+312]
    assert start_ids=={0,1,2}
    assert len(observed)==1
    # The strong signal dominates both weak, irrespective of Python enqueue order
    # or Warp radio index; genuine source and Warp must give the SAME result.
    assert len(sim_received)==1 and int(sim_received[0]['source'])==power_strong_idx
    assert observed[0]['stats']['stats_gcs']==len(sim_received)==1
