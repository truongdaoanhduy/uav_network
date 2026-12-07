"""V312 source provenance and supported-behavior contract for GPU A2A routing.

Only marks the specific upstream Greedy/DSDV primitives tested, not whole
UavNetSim router parity. The upstream code and Git pin must be intact.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess

from scripts.gpu.v309_uavnetsim_borrowed_contract import UPSTREAM_COMMIT

ROUTING_SOURCE_FILES = (
    'routing/greedy/greedy.py',
    'routing/greedy/greedy_neighbor_table.py',
    'routing/greedy/greedy_packet.py',
    'routing/dsdv/dsdv.py',
    'routing/dsdv/dsdv_routing_table.py',
    'routing/dsdv/dsdv_packet.py',
    'routing/parameters.py',
    'mac/csma_ca.py',
    'entities/drone.py',
    'entities/packet.py',
    'simulator/metrics.py',
)


def verify_v312_routing_source(root: Path, params) -> dict:
    if params.routing_profile not in ('greedy','dsdv'):
        raise ValueError('V312 requires explicit greedy or dsdv routing')
    if params.obstacle_model != 'uavnetsim_a2a':
        raise ValueError('V312 requires source-pinned UavNetSim A2A PHY')
    up=Path(root)/'third_party/UavNetSim'
    current=subprocess.check_output(['git','-C',str(up),'rev-parse','HEAD'],text=True).strip()
    if current!=UPSTREAM_COMMIT:
        raise RuntimeError(f'V312 wrong upstream pin: {current}')
    hashes={}
    for rel in ROUTING_SOURCE_FILES:
        on_disk=(up/rel).read_bytes()
        pinned=subprocess.check_output(['git','-C',str(up),'show',f'{current}:{rel}'])
        if on_disk!=pinned:
            raise RuntimeError(f'V312 original UavNetSim source modified: {rel}')
        hashes[rel]=hashlib.sha256(on_disk).hexdigest()
    return {
        'status':'V312_PINNED_ROUTING_SOURCE_PASS',
        'source_pin':UPSTREAM_COMMIT,
        'effective_routing':params.routing_profile,
        'effective_phy':'uavnetsim_a2a',
        'original_routing_source_sha256':hashes,
        'borrowed_upstream_decisions':[
            'Greedy: compare 3D Euclidean neighbor-to-destination distances, greedy local minimum',
            'DSDV: destination seq+2 on periodic advertisement, newer seq wins, equal-seq metric comparison',
            'DSDV: expired next-hop poisoning; sequence increment on invalidation',
            'MAC: packet TTL counts each DATA TX/retry, drop at n_radios+1',
            'GCS: unique DATA deliveries and generated packet PDR/mean E2E delay',
        ],
        'explicit_non_parity':[
            'Routing HELLO scheduler coalescing vs SimPy packet queue',
            'DSDV triggered update-on-break, check_waiting_list, exact sequence-invalidity convergence',
            'Greedy source simulator-global destination.coords; not exposed to actor observation',
            'Warp SplitMix64 routing/MAC randomness vs Python Random stream',
            'Fixed custom 12B DS application payload, GCS E2E ACK and store-carry',
            'One-channel A2A for 1024 worlds; Sionna RT/multi-channel intentionally not enabled',
            'Network receiver-lock event semantics not bit-identical for every collision timeline',
            'Metrics at cutoff vs matured full-episode cohorts and alternative throughput definitions',
        ],
        'full_uavnetsim_equivalence_proven':False,
    }
