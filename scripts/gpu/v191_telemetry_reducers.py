"""Pure V191 raw-data reducers: NO W&B mutations, NO simulated values.

All plotting methods are derived AFTER training from the same immutable rows.
Episode sample != episode window mean != vector-step reward mean.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from scripts.gpu.v190_episode_observability import aggregate, METRICS


def rows(path:Path):
    with Path(path).open(encoding='utf8') as f:
        for line_no,line in enumerate(f,1):
            if not line.strip():continue
            try:row=json.loads(line)
            except json.JSONDecodeError as exc:raise ValueError(f'Bad JSONL line {line_no}') from exc
            if not isinstance(row,dict):raise ValueError('Non-object JSONL record')
            yield row


def put(f,row):f.write(json.dumps(row,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n')


def finite(v):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(float(v)):
        raise ValueError('Nonfinite/non-numeric telemetry')
    return float(v)


def episodes(src:Path,windows:tuple[int,...],sample_every:tuple[int,...],output:Path,*,envs:int)->dict:
    counts={w:0 for w in windows}
    sample_counts={s:0 for s in sample_every}
    pending={w:[] for w in windows}
    prior_step=0;prior_policy=-1;episodes_total=0
    with (output/'episode_windows.jsonl').open('x') as dest, (output/'episode_samples.jsonl').open('x') as samples:
        for record in rows(src):
            n=int(record.get('episode_index',0))
            if record.get('schema')!='V190_COMPLETED_EPISODE_V1' or n!=episodes_total+1:
                raise ValueError('Missing/duplicate/reordered completed episode')
            vector=int(record['vector_step']);version=int(record['policy_version'])
            if vector<prior_step or vector<1 or version<prior_policy or version<0:
                raise ValueError('Nonmonotone training vector/policy chronology')
            if int(record['true_transition_count'])!=vector*envs:
                raise ValueError('Episode/env transition axis differs from reward source')
            if not (0<=int(record['env_id'])<envs):raise ValueError('Invalid environment ID')
            for key in METRICS:
                if key in record:finite(record[key])
            if 'termination_reason_mask' in record and int(record['termination_reason_mask'])<0:
                raise ValueError('Invalid episode termination mask')
            if 'episode_start_vector_step' in record:
                start=int(record['episode_start_vector_step'])
                if start<1 or start>vector or start!=vector-int(record['length'])+1:
                    raise ValueError('Wrong episode start provenance')
            prior_step=vector;prior_policy=version;episodes_total=n
            for s in sample_every:
                if n==1 or n%s==0:
                    put(samples,{'sample_every':s,**record});sample_counts[s]+=1
            for w,batch in pending.items():
                batch.append(record)
                if len(batch)==w:
                    put(dest,aggregate(batch,window=w));counts[w]+=1;batch.clear()
        if not episodes_total:raise ValueError('No completed training episodes')
        for w,batch in pending.items():
            if batch:put(dest,aggregate(batch,window=w));counts[w]+=1
    return dict(episodes=episodes_total,episode_last_step=prior_step,
                episode_sample_points=sample_counts,episode_window_points=counts)


def reward(src:Path,windows:tuple[int,...],output:Path)->dict:
    pending={w:[] for w in windows};count={w:0 for w in windows}
    total=0;envs=None
    def make(block,w):
        n=sum(int(r['num_envs']) for r in block)
        s=math.fsum(finite(r['reward_sum']) for r in block)
        ss=math.fsum(finite(r['reward_sum_sq']) for r in block)
        var=max(0.0,ss/n-(s/n)**2)
        neg=sum(int(r['negative_reward_rows']) for r in block)
        return dict(window=w,count_vector_steps=len(block),count_transitions=n,
                    vector_step_start=int(block[0]['vector_step']),
                    vector_step_end=int(block[-1]['vector_step']),
                    true_transition_count=int(block[-1]['true_transition_count']),
                    reward_mean=s/n,reward_std=math.sqrt(var),
                    reward_min=min(finite(x['reward_min']) for x in block),
                    reward_max=max(finite(x['reward_max']) for x in block),
                    negative_reward_fraction=neg/n)
    with (output/'reward_step_windows.jsonl').open('x') as dest:
        for record in rows(src):
            step=int(record['vector_step']);n=int(record['num_envs'])
            if step!=total+1 or n<1 or (envs is not None and n!=envs):
                raise ValueError('Missing/duplicate reward vector step or env count drift')
            if int(record['true_transition_count'])!=step*n:
                raise ValueError('Reward transitions mismatch')
            for k in ('reward_mean','reward_std','reward_sum','reward_sum_sq','reward_min','reward_max'):
                finite(record[k])
            if not math.isclose(finite(record['reward_mean']),finite(record['reward_sum'])/n,rel_tol=1e-5,abs_tol=1e-5):
                raise ValueError('Reward sum/mean mismatch')
            neg=int(record['negative_reward_rows'])
            if not 0<=neg<=n:raise ValueError('Bad negative-reward count')
            total=step;envs=n
            for w,batch in pending.items():
                batch.append(record)
                if len(batch)==w:
                    put(dest,make(batch,w));count[w]+=1;batch.clear()
        if not total:raise ValueError('No vector-step reward records')
        for w,batch in pending.items():
            if batch:put(dest,make(batch,w));count[w]+=1
    return dict(reward_steps=total,envs=envs,reward_window_points=count)


def optimizer(src:Path,windows:tuple[int,...],output:Path)->dict:
    pending={w:[] for w in windows};counts={w:0 for w in windows}
    total=0;last_vec=0
    def make(batch,w):
        names={k for row in batch for k in row['metrics']}
        metrics={}
        for key in sorted(names):
            vals=[finite(r['metrics'][key]) for r in batch if key in r['metrics']]
            mu=math.fsum(vals)/len(vals)
            metrics[key]=dict(mean=mu,std=math.sqrt(math.fsum((v-mu)**2 for v in vals)/len(vals)),valid_n=len(vals))
        return dict(window=w,count_updates=len(batch),optimizer_start=batch[0]['optimizer_step'],
                    optimizer_end=batch[-1]['optimizer_step'],
                    vector_step=batch[-1]['vector_step'],
                    true_transition_count=batch[-1]['true_transition_count'],metrics=metrics)
    with (output/'optimizer_windows.jsonl').open('x') as dest:
        for rec in rows(src):
            u=int(rec['optimizer_step']);v=int(rec['vector_step'])
            if u!=total+1 or v<last_vec or v<1:
                raise ValueError('Missing/duplicate optimizer update or out-of-order vector step')
            if not rec['metrics']:raise ValueError('Empty optimizer update')
            if int(rec['true_transition_count'])<v:
                raise ValueError('Malformed optimizer transition axis')
            for value in rec['metrics'].values():finite(value)
            total=u;last_vec=v
            for w,batch in pending.items():
                batch.append(rec)
                if len(batch)==w:
                    put(dest,make(batch,w));counts[w]+=1;batch.clear()
        if total<1:raise ValueError('No optimizer updates')
        for w,batch in pending.items():
            if batch:put(dest,make(batch,w));counts[w]+=1
    return dict(optimizer_updates=total,optimizer_last_step=last_vec,
                optimizer_window_points=counts)
