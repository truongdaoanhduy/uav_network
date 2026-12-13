"""CPU-only matched-arrival UavNetSim benchmark, not the RL mission policy.

The pinned source generates Poisson traffic independent of DSDV route and
MAC queue size, chooses a uniformly random destination among other drones,
and Metrics.record_generated counts every DATA before checking the queue.
This adapter takes an identical explicit event tape and injects its DATA
into the actual Warp DSDV queue (including when no route exists).
It uses source DATA airtime (58B headers + 1024B payload at 2Mbps), with
zero DS evidence entries. This intentionally does NOT alter Zhang's
application, GCS mission PDR or actor action mask.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence
import random

import numpy as np

from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, SimDimsV67, PKT_DATA, PKT_TTL_US, wp

if HAS_WARP:
    from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
    from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67

    @wp.kernel
    def inject_source_data_event_v330(
        s: NetworkBuffersV67, dims: SimDimsV67,
        src: int, dst: int, seq: int,
    ):
        e=wp.tid()
        if s.overflow[e] != wp.uint8(0):
            return
        if dims.route_mode != 2 or src < 0 or src >= dims.n_radio or (
            dst < 0 or dst >= dims.n_radio or src == dst or seq <= 0
        ):
            s.overflow[e]=wp.uint8(1)
            return
        if s.source_bench_enabled[e] == wp.uint8(0):
            # Explicit source mode; no mixing with mission's DS injector.
            s.source_bench_enabled[e]=wp.uint8(1)
        wp.atomic_add(s.source_bench_generated,e,1)
        # Metrics.record_generated runs *before* the finite source MAC queue.
        # Packet ID stays stable across MAC retries and relay shallow-copy.
        slot=_qpush_v67(
            NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),dims,e,src,PKT_DATA,seq,src,dst,seq,
            s.now[e]+PKT_TTL_US,wp.uint32(1)<<wp.uint32(src),0,0,
        )
        if slot >= 0:
            # no DS records; packet has source length specified by header_us
            s.q_entries[e,src,slot]=wp.uint8(0)


@dataclass(frozen=True)
class TrafficArrival:
    time_us: int
    src: int
    dst: int
    seq: int


def generate_source_style_tape(
    *, n_nodes: int, duration_us: int, rate_per_uav_hz: float = 5.0,
    seed: int = 44,
) -> list[TrafficArrival]:
    """Independent Poisson clocks and uniform other-node destinations.

    A *common traffic tape* must be injected into source and Warp for parity.
    This helper is distribution-compatible, not bit-identical to the
    original simulator's per-drone RNG (which also draws mobility/channel).
    """
    if n_nodes < 2 or n_nodes > 32 or duration_us < 0 or not (rate_per_uav_hz > 0.0):
        raise ValueError("invalid traffic parameters")
    tape=[]
    seq=0
    per_node=[]
    for source in range(n_nodes):
        rng=random.Random(seed + source)
        t=0
        row=[]
        while True:
            t+=max(1,round(rng.expovariate(rate_per_uav_hz)*1_000_000.0))
            if t>=duration_us:
                break
            candidates=[x for x in range(n_nodes) if x!=source]
            row.append((t,source,rng.choice(candidates)))
        per_node.extend(row)
    for t,source,dest in sorted(per_node):
        seq+=1
        tape.append(TrafficArrival(t,source,dest,seq))
    return tape


def run_source_tape_cpu(net, tape: Sequence[TrafficArrival], *, until_us: int,
                        max_events: int = 4096) -> dict:
    """Run identical arrivals on Warp CPU, on an independent source bench net.

    The source simulator must be fed the SAME tape externally to compare
    PHY/MAC trace; source's own random generator is not a common random tape.
    """
    if net.device != "cpu" or net.envs != 1 or net.routing_profile != "dsdv":
        raise ValueError("source traffic benchmark is CPU-only, one env, DSDV")
    if int(net.data["source_bench_generated"].numpy()[0]) or int(net.data["pdr_gcs_offered"].numpy()[0]):
        raise ValueError("fresh isolated net required; never mix with Actor data")
    net.dims.data_header_us=4328  # (58+1024) bytes * 4 us at 2 Mbps
    # Original pinned source PACKET_ARRIVAL_RATE=5 and AVERAGE_PAYLOAD_LENGTH=8192b.
    now=int(net.data["now"].numpy()[0])
    if until_us<now: raise ValueError("until_us must not precede network clock")
    previous=now
    for ev in tape:
        if not previous <= ev.time_us <= until_us:
            raise ValueError("tape order or bounds invalid")
        delay=ev.time_us-previous
        if delay:
            net.step(duration_us=delay,max_events=max_events)
        wp.launch(inject_source_data_event_v330,dim=1,
                  inputs=[net.state,net.dims,int(ev.src),int(ev.dst),int(ev.seq)],
                  device="cpu")
        previous=ev.time_us
    if until_us>previous:
        net.step(duration_us=until_us-previous,max_events=max_events)
    generated=int(net.data["source_bench_generated"].numpy()[0])
    delivered=int(net.data["source_bench_delivered"].numpy()[0])
    overflow=int(net.data["overflow"].numpy()[0])
    return dict(generated=generated,delivered=delivered,overflow=overflow,
                pdr_percent=100*delivered/generated if generated else 0.,
                offered_gcs_mission=int(net.data["pdr_gcs_offered"].numpy()[0]),
                source_workload=True)
