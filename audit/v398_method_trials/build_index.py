"""Build evidence tables from finished, hash-verified V398 trial outputs."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    records=[]
    for p in sorted((HERE/'evidence').rglob('*.json')):
        d=json.loads(p.read_text())
        if d.get('schema') not in ('V398_SINGLE_METHOD_REAL_REPLAY','V398_SINGLE_METHOD_REAL_ONLINE'):
            continue
        assert d['strict_fp32'] and not d['convergence_proven'] and not d['production_default_changed'],p
        f=d['trajectory'][-1]
        assert all(x['finite'] for x in d['trajectory']),p
        receipt=p.with_name(p.stem+'_RECEIPT.json')
        if receipt.exists():
            r=json.loads(receipt.read_text())
            assert r['exit_code']==0 and r['result_sha256']==sha(p),p
            assert r['log_sha256']==sha(p.with_suffix('.log')),p
        item={'case':d['case'],'device':d['device'],'online':d['online_training'],
              'seed':d['args']['seed'],'critic_updates':f['critic_updates'],'actor_updates':f['actor_updates'],
              'final_sat99_pct':f['sat99_pct'],'final_sat95_pct':f['sat95_pct'],
              'sampled_peak_sat99_pct':max(x['sat99_pct'] for x in d['trajectory']),
              'raw_abs_mean':f['raw_abs_mean'],'raw_abs_max':f['raw_abs_max'],
              'feature_norm_mean':f['feature_norm_mean'],
              'continuous_head_weight_norm':f['continuous_head_weight_norm'],
              'head_weight_plus_bias_max':max(f['continuous_head_weight_plus_bias_bound']),
              'mapping_J_row_norm_mean':f['executed_mapping_jacobian']['row_norm_mean_active'],
              'mapping_J_row_under1e6_pct':f['executed_mapping_jacobian']['row_norm_under1e6_pct_active'],
              'route_entropy_mean':f['route_entropy_mean'],
              'q1_policy_minus_replay':f['critic_comparison']['q1_policy_minus_replay'],
              'wall_s':d['wall_s'],'dataset_sha256':d.get('dataset_sha256'),
              'minibatch_schedule_sha256':d.get('minibatch_schedule_sha256'),
              'source':str(p.relative_to(ROOT)),'sha256':sha(p)}
        if d['online_training']:
            summary=d['run_summary'];evaluation=summary.get('last_eval',{})
            # Keep the complete raw summary; schema names may vary by runner.
            item['run_summary']=summary
        records.append(item)
    path=HERE/'EXPERIMENTS_V398.json'
    path.write_text(json.dumps({'schema':'V398_MEASURED_EXPERIMENT_INDEX','count':len(records),
        'limitation':'Observed checkpoints; raw action near-boundary is not tanh saturation for IG; online samples are minibatches.',
        'experiments':records},indent=2,allow_nan=False)+'\n')
    fields=[k for k in records[0] if k!='run_summary'] if records else []
    with (HERE/'EXPERIMENTS_V398.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(records)
    counts={}
    for r in records:
        key=f"{r['device']} / {'online' if r['online'] else 'offline'}"
        counts[key]=counts.get(key,0)+1
    print(json.dumps({'count':len(records),'groups':counts}))


if __name__=='__main__':
    main()
