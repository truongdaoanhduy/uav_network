"""V394 CPU pilot reward ablation: 3 seeds, Pareto not fake optimality.

This is descriptive *training* pilot analysis; it is NOT an unbiased held-out
policy evaluation. Do not rank unlike rewards by raw summed reward. End-of-run
PDR is cutoff ratio, not TTL-matured full-episode PDR.
"""
from __future__ import annotations
import csv,json,math,statistics as st
from pathlib import Path

METRICS=(
    ('gcs_packets',True),
    ('gcs_delivery_fraction_at_cutoff',True),
    ('mac_actual_retransmit_starts_v393',False),
    ('ack_phy_fail',False),
    ('radio_energy_j',False),
)


def pareto_front_v394(arms:list[dict])->list[dict]:
    """5-way non-dominated arms; avoids an invented scalar reward scale."""
    for a in arms:
        if a.get('gcs_delivery_fraction_at_cutoff') is None:
            raise ValueError('PDR cannot be undefined for Pareto comparison')
        for key,_ in METRICS:
            v=a.get(key)
            if type(v) not in (float,int) or not math.isfinite(v):
                raise ValueError('Nonfinite/invalid Pareto criterion '+key)
    def dominates(a,b):
        weak=all(a[k]>=b[k] if maximize else a[k]<=b[k]
                 for k,maximize in METRICS)
        strong=any(a[k]>b[k] if maximize else a[k]<b[k]
                   for k,maximize in METRICS)
        return weak and strong
    return [a for i,a in enumerate(arms)
            if not any(dominates(other,a) for j,other in enumerate(arms) if j!=i)]


def summarize_reward_grid_v394(old_path:Path,new_path:Path,output_dir:Path)->dict:
    """Join old V393 arms and new V394 at identical 8world/200step budget."""
    older=json.loads(Path(old_path).read_text());new=json.loads(Path(new_path).read_text())
    if len(older)!=18 or len(new)!=24:
        raise ValueError('Expected complete 18 V393 + 24 V394 CPU pilot runs')
    presets={'zhang_oracle_v392':(1.,2.),'gcs_delivered_v393':(0.,2.),
             'gcs_balanced_v393':(.2,24.)}
    rows=[]
    for a in older:
        local,gcs=presets[a['reward_mode']]
        row=dict(a,local=local,gcs=gcs,ack=a['ack_mode'],source='V393')
        rows.append(row)
    for a in new:
        rows.append(dict(a,source='V394'))
    grouped={}
    for row in rows:
        key=(row['local'],row['gcs'],row['ack'])
        grouped.setdefault(key,[]).append(row)
    if len(grouped)!=14:
        raise ValueError('Seven reward arms expected for each ACK mode')
    summary=[]
    additional=('gcs_offered_cutoff','mac_retries','reward_total','energy_total_battery_drain_j')
    for (local,gcs,ack),item in sorted(grouped.items()):
        if sorted(v['seed'] for v in item)!=[44,45,46]:
            raise ValueError('Missing/duplicate seeds in one experimental arm')
        row=dict(arm=f'L{local:.2f}_G{gcs:.2f}',local=local,gcs=gcs,ack=ack,
                 sample_seeds=3,source=item[0]['source'])
        for name,_ in METRICS:
            row[name]=st.mean(float(v[name]) for v in item)
            row[name+'_sd']=st.stdev(float(v[name]) for v in item)
        for name in additional:
            row[name]=st.mean(float(v[name]) for v in item)
        summary.append(row)
    for ack in ('fixed','learned'):
        front=pareto_front_v394([r for r in summary if r['ack']==ack])
        front_ids={r['arm'] for r in front}
        for row in summary:
            if row['ack']==ack:
                row['pareto_nondominated']=row['arm'] in front_ids
    result={'evidence_level':'descriptive 3-seed pilot, not learned policy heldout or optimality proof',
        'source_pilot_runs_v393':18,'new_pilot_runs_v394':24,
        'budget':dict(worlds=8,steps=200,batch=64,replay=4096,updates=185,
                      seeds=[44,45,46],learned_power_max_w=.1),
        'metrics':'Cutoff GCS received/offered, NOT matured terminal PDR',
        'criteria':dict(METRICS),'summary':summary}
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/'V394_REWARD_GRID_42_TOTAL_AGGREGATE.json').write_text(json.dumps(result,indent=2)+'\n')
    with (output_dir/'V394_REWARD_GRID_42_TOTAL_AGGREGATE.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0].keys()))
        w.writeheader();w.writerows(summary)
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--v393',type=Path,required=True)
    p.add_argument('--v394',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    r=summarize_reward_grid_v394(a.v393,a.v394,a.output_dir)
    print(json.dumps(r,indent=2))
