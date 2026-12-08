"""V330 pinned source Metrics generated-PDR denominator vs isolated Warp source tape."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.source_workload_v330 import (
    TrafficArrival,generate_source_style_tape,run_source_tape_cpu,
)
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67

UP=Path(__file__).resolve().parents[1]/"third_party/UavNetSim"
sys.path.insert(0,str(UP))
from simulator.metrics import Metrics


def _source_metrics(tape):
    events=[]
    sim=SimpleNamespace(env=SimpleNamespace(now=0),
                       event_bus=SimpleNamespace(publish=lambda *a,**kw:events.append((a,kw))))
    metrics=Metrics(sim)
    for entry in tape:
        sim.env.now=entry.time_us
        packet=SimpleNamespace(packet_id=entry.seq,src_drone=SimpleNamespace(identifier=entry.src),
                               dst_drone=SimpleNamespace(identifier=entry.dst),
                               packet_length=8656,channel_id=1)
        metrics.record_generated(packet)
    return metrics,events


def _net():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=2,q_cap=200,k_entries=1,
                                    routing_profile="dsdv",source_multichannel=True,device="cpu")
    n.set_channel_gain(np.zeros((1,7,7),np.float32))
    return n


def test_same_no_route_arrival_is_generated_on_both_source_and_warp():
    tape=[TrafficArrival(time_us=100_000,src=0,dst=6,seq=1)]
    original,events=_source_metrics(tape)
    result=run_source_tape_cpu(_net(),tape,until_us=140_000)
    assert original.datapacket_generated_num==1
    assert len(events)==1 and events[0][0][0]=="packet_generated"
    assert result==dict(generated=1,delivered=0,overflow=0,pdr_percent=0.,
                        offered_gcs_mission=0,source_workload=True)


def test_source_and_warp_generated_count_with_identical_poisson_style_tape():
    tape=generate_source_style_tape(n_nodes=7,duration_us=800_000,rate_per_uav_hz=5.,seed=44)
    assert tape and all(0 <= ev.src <= 6 and ev.dst != ev.src for ev in tape)
    assert sorted(ev.time_us for ev in tape)==[ev.time_us for ev in tape]
    source,_=_source_metrics(tape)
    result=run_source_tape_cpu(_net(),tape,until_us=800_000)
    assert source.datapacket_generated_num==len(tape)
    assert result["generated"]==source.datapacket_generated_num
    assert result["delivered"]==0
    assert result["offered_gcs_mission"]==0
    assert result["overflow"]==0


def test_source_benchmark_rejects_mixed_rl_gcs_workload():
    n=_net()
    # Source and policy traffic denominators must never be silently mixed.
    a=n.data["pdr_gcs_offered"].numpy()
    a[0]=1
    wp.copy(n.data["pdr_gcs_offered"],wp.array(a,dtype=wp.int32,device="cpu"))
    with pytest.raises(ValueError,match="isolated"):
        run_source_tape_cpu(n,[],until_us=1000)

@wp.kernel
def _source_direct_route(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    # Keep a direct DSDV route and suppress unrelated HELLO to isolate
    # packet generation, 1024B payload airtime, PHY RX and hop ACK.
    s.route_hop[e,0,d.gcs_id]=wp.int8(d.gcs_id)
    s.route_expiry[e,0,d.gcs_id]=2_000_000_000
    s.route_dist[e,0,d.gcs_id]=wp.int8(1)
    for r in range(d.n_radio):
        s.hello_due[e,r]=2_000_000_000


def test_matched_benchmark_counts_genuine_warp_data_delivery_without_project_e2e_ack():
    n=_net()
    gain=np.zeros((1,7,7),dtype=np.float32)
    gain[0,0,6]=gain[0,6,0]=1e-6
    n.set_channel_gain(gain)
    wp.launch(_source_direct_route,dim=1,inputs=[n.state,n.dims],device="cpu")
    result=run_source_tape_cpu(n,[TrafficArrival(time_us=100_000,src=0,dst=6,seq=1)],until_us=300_000)
    assert result["generated"]==1
    assert result["delivered"]==1
    assert result["pdr_percent"]==100.
    assert int(n.data["stats_e2e"].numpy()[0])==0
    assert int(n.data["stats_gcs"].numpy()[0])==1
    assert int(n.data["overflow"].numpy()[0])==0
    # Source length: (58 B headers + 1024 B payload) / 2Mbps.
    assert n.dims.data_header_us == 4328
