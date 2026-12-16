"""CPU reward/power and episode-completion metrics with explicit provenance."""
from __future__ import annotations
import torch


def powered_sample_v387(hello:torch.Tensor,data:torch.Tensor,alive:torch.Tensor):
    """(sum_hello,sum_data,active_samples,max_hello,max_data), not fake P_MIN."""
    mask=alive.bool()
    if not bool(mask.any()):
        return 0.,0.,0,0.,0.
    return (float(hello[mask].sum()),float(data[mask].sum()),
            int(mask.sum()),float(hello[mask].max()),float(data[mask].max()))


def mean_active_power_v387(total:float,active_samples:int):
    """When no radio is alive this mean is undefined, not 25 mW."""
    return float(total/active_samples) if active_samples else None


def completed_neighbor82_before_reset_v387(network,done_mask):
    """Capture *completed* episode's GCS metrics before reset destroys them.

    Keeps packet cohort validity/PDR from source metric reader unchanged;
    aggregates rows only for completed worlds, without fabricating PDR=100%.
    """
    import numpy as np
    from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
    mask=(done_mask.detach().to(device='cpu',dtype=torch.bool).numpy()
          if isinstance(done_mask,torch.Tensor) else np.asarray(done_mask,dtype=bool))
    data=read_neighbor82_gcs_metrics_v381(network)
    if mask.shape!=(len(data['rows']),):
        raise ValueError('Mismatch between completion mask and world count')
    return [dict(row) for i,row in enumerate(data['rows']) if mask[i]]


def accumulate_neighbor82_completed_v387(network,done_mask,old=None):
    """O(1) per episode completed metrics, valid after automatic world reset."""
    r=dict(old) if old else dict(completed_episodes=0,generated_to_gcs=0,
        delivered_to_gcs=0,wire_bits=0,hello_generated=0,invalid_episodes=0,
        unmatured_episodes=0,delivered_delay_ms_total=0.,
        mean_e2e_delay_ms=None,completed_pdr_percent=None,
        matured_valid_completed_episodes_v393=0,matured_valid_offered_v393=0,
        matured_valid_received_v393=0,matured_valid_pdr_percent_v393=None)
    if 'actual_gcs_arrivals_v420' not in r:
        r.update(actual_gcs_arrivals_v420=0,valid_actual_gcs_arrivals_v420=0,
            legacy_arrival_denominator_unrecoverable_v420=bool(old and r['completed_episodes']))
    # Packet-level censoring, distinct from the number of affected episodes.
    # Historical aggregate checkpoints cannot reconstruct earlier snapshots.
    r.setdefault('unmatured_packets_at_cutoff_v418',None if old else 0)
    if 'valid_completed_episodes' not in r:
        # V387 checkpoints retain whole-run values, but an invalid history
        # cannot be decomposed retroactively. Do not invent missing counts.
        unknown=bool(old and r['invalid_episodes'])
        r.update(valid_completed_episodes=0 if unknown else r['completed_episodes'],
            valid_generated_to_gcs=0 if unknown else r['generated_to_gcs'],
            valid_delivered_to_gcs=0 if unknown else r['delivered_to_gcs'],
            valid_delivered_delay_ms_total=0. if unknown else r['delivered_delay_ms_total'],
            legacy_valid_subset_unrecoverable=unknown)
    if 'matured_valid_completed_episodes_v393' not in r:
        # Historical checkpoint output cannot reconstruct which prior episode
        # cohorts had reached TTL. Count only newly observed matured episodes.
        r.update(matured_valid_completed_episodes_v393=0,
                 matured_valid_offered_v393=0,matured_valid_received_v393=0,
                 matured_valid_pdr_percent_v393=None,
                 matured_v393_history_unrecoverable=bool(old and r['completed_episodes']))
    for x in completed_neighbor82_before_reset_v387(network,done_mask):
        arrivals=int(x.get('actual_gcs_arrivals',x['delivered_to_gcs']))
        r['actual_gcs_arrivals_v420']+=arrivals
        packet_count=x.get('active_unmatured_cohorts_in_ring')
        if packet_count is None:
            r['unmatured_packets_at_cutoff_v418']=None
        elif r['unmatured_packets_at_cutoff_v418'] is not None:
            r['unmatured_packets_at_cutoff_v418'] += int(packet_count)
        if (not x['cohort_invalid'] and x['pdr_matured_at_cutoff']
                and int(x['generated_to_gcs'])>0):
            r['matured_valid_completed_episodes_v393']+=1
            r['matured_valid_offered_v393']+=int(x['generated_to_gcs'])
            r['matured_valid_received_v393']+=int(x['delivered_to_gcs'])
        r['completed_episodes']+=1
        if not x['cohort_invalid']:
            r['valid_completed_episodes']+=1
            r['valid_generated_to_gcs']+=int(x['generated_to_gcs'])
            r['valid_delivered_to_gcs']+=int(x['delivered_to_gcs'])
            r['valid_actual_gcs_arrivals_v420']+=arrivals
            r['valid_delivered_delay_ms_total']+=float(x['mean_e2e_delay_ms'] or 0.)*arrivals
        for source,dest in (('generated_to_gcs','generated_to_gcs'),
            ('delivered_to_gcs','delivered_to_gcs'),('gcs_delivered_wire_bits','wire_bits'),
            ('hello_generated','hello_generated')):
            r[dest]+=int(x[source])
        r['invalid_episodes']+=int(x['cohort_invalid'])
        r['unmatured_episodes']+=int(not x['pdr_matured_at_cutoff'] and x['generated_to_gcs']>0)
        r['delivered_delay_ms_total']+=float(x['mean_e2e_delay_ms'] or 0.)*arrivals
    good=r['delivered_to_gcs']
    sent=r['generated_to_gcs']
    arrivals=r['actual_gcs_arrivals_v420'];valid_arrivals=r['valid_actual_gcs_arrivals_v420']
    recoverable=not r['legacy_arrival_denominator_unrecoverable_v420']
    r['mean_e2e_delay_ms']=r['delivered_delay_ms_total']/arrivals if arrivals and not r['invalid_episodes'] and recoverable else None
    # Report cutoff PDR only; do not imply that missing packets had matured.
    r['completed_pdr_percent']=100.*good/sent if sent and not r['invalid_episodes'] else None
    sent_valid=r['valid_generated_to_gcs'];good_valid=r['valid_delivered_to_gcs']
    r['valid_completed_pdr_percent']=100.*good_valid/sent_valid if sent_valid else None
    r['valid_mean_e2e_delay_ms']=r['valid_delivered_delay_ms_total']/valid_arrivals if valid_arrivals and recoverable else None
    mature_offered=r['matured_valid_offered_v393']
    r['matured_valid_pdr_percent_v393']=(
        100.*r['matured_valid_received_v393']/mature_offered if mature_offered else None)
    r['matured_valid_pdr_definition_v393']='received/gcs_offered over completed valid TTL-matured cohorts only'
    r['valid_subset_scope']=('cohort_valid_completed_episodes_since_checkpoint_migration'
        if r['legacy_valid_subset_unrecoverable'] else 'cohort_valid_completed_episodes')
    return r


def neighbor82_snapshot_before_reset_v388(network, terminal_worlds=None):
    """Per-world last-step snapshot, kept distinct from whole-run aggregates."""
    from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
    from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
    gcs=read_neighbor82_gcs_metrics_v381(network)
    if isinstance(terminal_worlds, torch.Tensor):
        terminal_worlds = terminal_worlds.detach().cpu().numpy()
    production=read_neighbor82_production_metrics_v381(network, terminal_worlds=terminal_worlds)
    for record in (gcs,production):record['snapshot_scope']='last_step_before_auto_reset'
    return dict(neighbor82_gcs_metrics=gcs,neighbor82_production_metrics=production)
