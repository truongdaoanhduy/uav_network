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
    mask=np.asarray(done_mask,dtype=bool)
    data=read_neighbor82_gcs_metrics_v381(network)
    if mask.shape!=(len(data['rows']),):
        raise ValueError('Mismatch between completion mask and world count')
    return [dict(row) for i,row in enumerate(data['rows']) if mask[i]]


def accumulate_neighbor82_completed_v387(network,done_mask,old=None):
    """O(1) per episode completed metrics, valid after automatic world reset."""
    r=dict(old) if old else dict(completed_episodes=0,generated_to_gcs=0,
        delivered_to_gcs=0,wire_bits=0,hello_generated=0,invalid_episodes=0,
        unmatured_episodes=0,delivered_delay_ms_total=0.,
        mean_e2e_delay_ms=None,completed_pdr_percent=None)
    for x in completed_neighbor82_before_reset_v387(network,done_mask):
        r['completed_episodes']+=1
        for source,dest in (('generated_to_gcs','generated_to_gcs'),
            ('delivered_to_gcs','delivered_to_gcs'),('gcs_delivered_wire_bits','wire_bits'),
            ('hello_generated','hello_generated')):
            r[dest]+=int(x[source])
        r['invalid_episodes']+=int(x['cohort_invalid'])
        r['unmatured_episodes']+=int(not x['pdr_matured_at_cutoff'] and x['generated_to_gcs']>0)
        r['delivered_delay_ms_total']+=float(x['mean_e2e_delay_ms'] or 0.)*int(x['delivered_to_gcs'])
    good=r['delivered_to_gcs']
    sent=r['generated_to_gcs']
    r['mean_e2e_delay_ms']=r['delivered_delay_ms_total']/good if good and not r['invalid_episodes'] else None
    # Report cutoff PDR only; do not imply that missing packets had matured.
    r['completed_pdr_percent']=100.*good/sent if sent and not r['invalid_episodes'] else None
    return r
