"""Source-faithful UavNetSim *GCS* delivery metrics for vectorized Warp worlds.

The original UavNetSim simulator/metrics.py defines:
PDR = (unique delivered / generated)*100;
E2E delay = average(receive_time - creation_time).
For GCS-only DS traffic these counters are sourced from the real event kernel.

This does NOT mislabel cutoff PDR as a matured cohort. Packet offers made
during the final 10s can still be in flight or expire after the sampled tick.
"""
from __future__ import annotations

import numpy as np


def read_uavnetsim_gcs_metrics_v312(net) -> dict:
    if getattr(net,'routing_profile','legacy') not in ('greedy','dsdv'):
        raise ValueError('V312 metrics require upstream-route mode (greedy/dsdv)')
    return _read_gcs_packet_metrics_common_v381(net)


def read_neighbor82_gcs_metrics_v381(net) -> dict:
    if getattr(net,'routing_profile','legacy') != 'neighbor82':
        raise ValueError('Neighbor82 GCS metrics require routing_profile=neighbor82')
    record = _read_gcs_packet_metrics_common_v381(net)
    record['source'] = 'Neighbor82 direct-neighbor application GCS packet counters; not UavNetSim DSDV parity'
    record['caveat'] = ('Neighbor82 actor-selected next hops; not source-derived DSDV multihop. '
                         'PDR at cutoff, with pending cohort maturity reported separately.')
    return record


def _read_gcs_packet_metrics_common_v381(net) -> dict:
    if net.dims.enable_pdr_audit != 1:
        raise ValueError('V312 metrics require audited per-source PDR cohorts')
    if hasattr(net.data['pdr_cohort_v308_enabled'],'device'):
        # D5-06: scalar KPIs + invalid/immature reductions stay on one device
        # and cross the device/host boundary in a SINGLE bounded transfer.
        import torch
        import warp as wp
        def t(k):
            return wp.to_torch(net.data[k]).to(dtype=torch.int64)
        enabled=t('pdr_cohort_v308_enabled')
        offered_d=t('pdr_gcs_offered')
        delivered_d=t('pdr_gcs_received')
        now_d=t('now')
        cohort_unmatured=((t('pdr_seq_v308')>0) &
            (t('pdr_expiry_v308')>now_d[:,None,None])).sum(dim=(1,2))
        if getattr(net.dims,'neighbor82_v377',0)!=0:
            from .gcs_packet_liveness_v414 import live_gcs_counts_v414
            # TTL maturity and reset censoring are distinct. An unexpired
            # offer remains immature even if its packet has already dropped.
            cohort_unmatured += wp.to_torch(live_gcs_counts_v414(
                net,expired_only=True)).to(dtype=torch.int64)
        invalid_d=(t('pdr_invalid')!=0).any(dim=1).to(dtype=torch.int64)
        names=('enabled','offered','delivered','delays','bits','hops','ctrl',
               'invalid','now','episode_start','unmatured','actual_gcs')
        packed=torch.stack((
            enabled,offered_d,delivered_d,
            t('stats_gcs_delivery_delay_us_v312'),
            t('stats_gcs_delivery_bits_v312'),t('stats_gcs_hops_v312'),
            t('stats_control_generated_v312'),invalid_d,now_d,
            t('mission_epoch_us'),cohort_unmatured,t('stats_gcs')),dim=1
        ).cpu().numpy()
        (enabled,offered,delivered,delays,bits,hops,ctrl,invalid,now,
         episode_start,unmatured,actual_gcs)=packed.T
        invalid=invalid.astype(bool)
        if np.any(enabled!=1):
            raise ValueError('V312 metrics require audited per-source PDR cohorts')
    else:
        # Legacy test stand-ins expose only .numpy(), not Warp .device.
        # This branch is not used for CUDA simulation.
        if net.dims.enable_pdr_audit != 1 or net.data['pdr_cohort_v308_enabled'].numpy().min() != 1:
            raise ValueError('V312 metrics require audited per-source PDR cohorts')
        offered=net.data['pdr_gcs_offered'].numpy().astype(np.int64)
        delivered=net.data['pdr_gcs_received'].numpy().astype(np.int64)
        delays=net.data['stats_gcs_delivery_delay_us_v312'].numpy().astype(np.int64)
        bits=net.data['stats_gcs_delivery_bits_v312'].numpy().astype(np.int64)
        hops=net.data['stats_gcs_hops_v312'].numpy().astype(np.int64)
        ctrl=net.data['stats_control_generated_v312'].numpy().astype(np.int64)
        invalid=np.any(net.data['pdr_invalid'].numpy()!=0,axis=1)
        now=net.data['now'].numpy().astype(np.int64)
        episode_start=net.data['mission_epoch_us'].numpy().astype(np.int64)
        cohort_exp=net.data['pdr_expiry_v308'].numpy().astype(np.int64)
        cohort_seq=net.data['pdr_seq_v308'].numpy().astype(np.int32)
        # In the V308 cohort registry, positive seq means offered but not yet
        # delivered, whereas negative seq marks successfully delivered packets.
        unmatured=np.logical_and(cohort_seq>0,cohort_exp>now[:,None,None]).sum(axis=(1,2))
        if getattr(net.dims,'neighbor82_v377',0)!=0:
            from .gcs_packet_liveness_v414 import live_gcs_counts_numpy_v420
            unmatured += live_gcs_counts_numpy_v420(net,expired_only=True)
        denom=np.maximum(1,offered)
        ddenom=np.maximum(1,delivered)
        elapsed=np.maximum(1,now-episode_start)
        actual_gcs=net.data['stats_gcs'].numpy().astype(np.int64)
    denom=np.maximum(1,offered)
    ddenom=np.maximum(1,actual_gcs)
    elapsed=now-episode_start
    if np.any(delivered>offered) or np.any(delivered>actual_gcs):
        raise RuntimeError('Inconsistent GCS PDR packet-accounting registry')
    out=[]
    for i in range(len(offered)):
        out.append({
            'world':i,'time_us':int(now[i]),
            'generated_to_gcs':int(offered[i]),
            'delivered_to_gcs':int(delivered[i]),
            'actual_gcs_arrivals':int(actual_gcs[i]),
            'pdr_percent_at_cutoff':float(100.*delivered[i]/offered[i]) if offered[i]>0 and not invalid[i] else None,
            'mean_e2e_delay_ms':float(delays[i]/ddenom[i]/1000.) if actual_gcs[i] and not invalid[i] else None,
            'gcs_delivered_wire_bits':int(bits[i]),
            # This is whole-window goodput, NOT the upstream mean per-packet rate.
            'window_goodput_kbps':float(bits[i]/(elapsed[i]/1e6)/1000.) if not invalid[i] and elapsed[i]>0 else None,
            'average_forward_hops':float(hops[i]/ddenom[i]) if actual_gcs[i] and not invalid[i] else None,
            'hello_generated':int(ctrl[i]),
            'hello_only_routing_load':float(ctrl[i]/ddenom[i]) if actual_gcs[i] and not invalid[i] else None,
            'cohort_invalid':bool(invalid[i]),
            'active_unmatured_cohorts_in_ring':int(unmatured[i]),
            'pdr_matured_at_cutoff':bool(offered[i]>0 and not invalid[i] and unmatured[i]==0),
            'pdr_definition':'received_unique_gcs_data/generated_unique_gcs_data',
        })
    return {
        'source':'UavNetSim simulator/metrics.py PDR and E2E delay, application-specialized GCS only',
        'routing_mode':net.routing_profile,
        'aggregation':'per_world',
        'rows':out,
        'all_valid_cohorts':bool(not invalid.any()),
        'whole_uavnetsim_metrics_equivalence':False,
        'caveat':'PDR is at cutoff, not guaranteed mature; throughput uses window delivered bits/time, not original per-packet throughput mean.',
    }
