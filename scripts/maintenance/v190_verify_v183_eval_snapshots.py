#!/usr/bin/env python3
"""Read-only cross-check of immutable V183 Val100 Actor snapshot archives vs W&B."""
from __future__ import annotations
import hashlib,json,math,zipfile
from pathlib import Path
import wandb
from huggingface_hub import HfApi,hf_hub_download

REPO='duy95/uav-search-diagnostics'
RUN='v1767ad3ed22d163'
PREFIX=f'runs/{RUN}/v157/matd3/seed-44/'
METRIC='validation/return/mean'
OUT=Path('/home/aduy/Downloads/V190_V183_EVAL_51_SNAPSHOT_AUDIT.json')

def main():
    api=HfApi()
    paths=api.list_repo_files(REPO,repo_type='dataset')
    vals=sorted(f for f in paths if f.startswith(PREFIX+'logs/validation_'))
    models=sorted(f for f in paths if f.startswith(PREFIX+'models/step'))
    tests=[f for f in paths if f.startswith(PREFIX+'logs/test_')]
    if len(vals)!=5 or len(models)!=51 or len(tests)!=1:
        raise RuntimeError(f'Incomplete archived Val/Actor/Test: {len(vals)}/{len(models)}/{len(tests)}')
    rows=[]
    for path in vals:
        archive=hf_hub_download(REPO,filename=path,repo_type='dataset')
        with zipfile.ZipFile(archive) as z:
            raw=z.read('validation.jsonl')
            manifest=json.loads(z.read('SHA256_MANIFEST.json'))
            if manifest['raw_sha256']!=hashlib.sha256(raw).hexdigest():
                raise RuntimeError('Validation archive SHA manifest mismatch: '+path)
            rows.extend(json.loads(line) for line in raw.decode().splitlines() if line.strip())
    if len(rows)!=len(models):raise RuntimeError('Checkpoint/validation count mismatch')
    steps=[r['vector_step'] for r in rows]
    expected=list(range(0,5000,100))+[4999]
    # 0,100,..4900 (50) plus final 4999 (1)
    if steps!=expected:raise RuntimeError('Val100 checkpoint step grid mismatch')
    model_map={Path(p).name.split('_')[0]:Path(p).name.split('_')[1].split('.')[0] for p in models}
    seeds=set()
    for row in rows:
        label='step'+str(row['vector_step']).zfill(8)
        if model_map.get(label)!=row['model_snapshot_sha256'][:12]:
            raise RuntimeError('Actor snapshot provenance/hash mismatch: '+label)
        e=row['evaluation']
        if e['completed_episodes']!=100 or e['deterministic'] is not True or row.get('comparison_paired') is not True:
            raise RuntimeError('Unpaired/non-deterministic/incomplete validation: '+label)
        seeds.add(e['eval_seed'])
        for k,v in e['metrics'].items():
            if v['count']!=100:raise RuntimeError('Metric sample count differs from Val100: '+k)
            for stat in ('mean','iqm','median','std'):
                if not math.isfinite(float(v[stat])):raise RuntimeError('Nonfinite EVAL: '+k+'/'+stat)
    if len(seeds)!=1:raise RuntimeError('Non-paired validation RNG seed')
    run=wandb.Api(timeout=24).run('truongdaoanhduy-uit/uav_search_target/'+RUN)
    hist=run.history(keys=[METRIC,'time/true_transitions'],samples=1000,pandas=False)
    wvals={int(x['time/true_transitions']):float(x[METRIC]) for x in hist if isinstance(x.get(METRIC),(int,float)) and isinstance(x.get('time/true_transitions'),(int,float))}
    if len(wvals)!=len(rows):raise RuntimeError(f'W&B EVAL missing checkpoints {len(wvals)}/{len(rows)}')
    for r in rows:
        axis=int(r['true_transition_count'])
        if axis not in wvals or not math.isclose(wvals[axis],r['evaluation']['metrics']['return']['mean'],abs_tol=1e-7,rel_tol=1e-8):
            raise RuntimeError('W&B/archived Val100 episodic return mismatch: '+str(axis))
    report={
        'run':RUN,'wandb_url':run.url,'hf_repo':REPO,
        'hf_validation_archives':len(vals),'validation_checkpoints':len(rows),
        'unique_snapshot_sha256_prefixes':len(set(r['model_snapshot_sha256'][:12] for r in rows)),
        'actor_artifacts':len(models),'heldout_test_archives':len(tests),
        'eval_episodes_per_checkpoint':100,
        'paired_eval_seed':list(seeds)[0],
        'first_vector_step':steps[0], 'last_vector_step':steps[-1],
        'wandb_return_points':len(wvals),
        'all_wandb_return_values_match_hf':True,
        'all_checkpoint_hash_prefixes_match_hf':True,
        'all_validation_metrics_count_100':True,
        'retraining_required_for_plot':False,
        'time_axis':'time/true_transitions (checkpoint vector_step * 4096)',
        'disclosure':'Post-training deferred Val100; NOT an online evaluation.'}
    OUT.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('EVAL_VALIDATION_AUDIT_PASS',json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
