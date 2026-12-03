"""V190 lossless completed-episode journal + deterministic multi-window aggregations.

Observability ONLY. No environment/actor/learner/reward changes.  Raw episodes
stay in the file/HF stream; only aggregated (32/64/128) windows go to W&B.
The episode index is completion order, NOT a policy-update index.  Identical
vector_step/policy_version across many episodes is retained, not interpolated.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

METRICS=(
    'return','length','gcs_delivery_pct','false_confirmed_cells',
    'team_coverage_pct','team_coverage_legal_pct',
    'gcs_delivered_coverage_pct','gcs_delivered_coverage_legal_pct',
    'battery_pct','full15_success','full25_success','safety_failed',
    'local_targets_found','local_target_discovery_pct',
    'ds_uav_ignorance_legal_mean','ds_gcs_ignorance_legal_mean',
)


def windows_from_string(text: str)->tuple[int,...]:
    try:
        windows=tuple(int(x.strip()) for x in text.split(','))
    except (ValueError,TypeError,AttributeError) as exc:
        raise ValueError('Episode windows must be comma-separated positive integers') from exc
    if not windows or len(set(windows))!=len(windows) or any(n<1 or n>100000 for n in windows):
        raise ValueError('Episode windows must be unique integers in [1,100000]')
    return windows


def _finite(value):
    if not isinstance(value,(int,float)) or not math.isfinite(float(value)):
        raise ValueError('Completed-episode metric must be finite numeric')
    return float(value)


def aggregate(rows:list[dict], *, window:int)->dict:
    """Immutable, exact non-overlapping window (including final short window)."""
    if not rows or not 1<=len(rows)<=window:
        raise ValueError('Window size does not match number of records')
    indices=[int(r['episode_index']) for r in rows]
    if indices!=list(range(indices[0],indices[0]+len(rows))):
        raise ValueError('Episode records are out of order or have gaps')
    if len(set(int(r['vector_step']) for r in rows))<1:
        raise ValueError('Missing vector step')
    names=tuple(k for k in METRICS if k in rows[0])
    if any(set(k for k in METRICS if k in r)!=set(names) for r in rows):
        raise ValueError('Episode metric schema drift within window')
    measures={}
    for name in names:
        values=[_finite(r[name]) for r in rows]
        mean=math.fsum(values)/len(values)
        variance=math.fsum((x-mean)**2 for x in values)/len(values)
        measures[name]={'mean':mean,'std':math.sqrt(max(0.0,variance))}
    return {
        'schema':'V190_EPISODE_WINDOW_V1','window':window,
        'count':len(rows),'episode_start':indices[0],
        'episode_end':indices[-1],
        'vector_step':int(rows[-1]['vector_step']),
        'true_transition_count':int(rows[-1]['true_transition_count']),
        'policy_version_start':int(rows[0]['policy_version']),
        'policy_version_end':int(rows[-1]['policy_version']),
        'metrics':measures,
    }


class EpisodeWindowJournal:
    """Emit actual per-episode rows and fixed windows immediately after completion.

    Opening pre-existing journals is disallowed: this is opt-in for FRESH runs.
    Each append is flushed before any coalescing, avoiding loss at 4,096-way
    simultaneous completion. Window summaries can always be rebuilt from raw.
    """

    def __init__(self,result_path:Path, *, windows:tuple[int,...]=(32,64,128),envs:int):
        if type(envs) is not int or envs<1 or not windows:
            raise ValueError('Invalid episode logger parameters')
        self.windows=tuple(windows)
        self.envs=envs
        self.raw_path=Path(result_path).with_suffix('.episodes.jsonl')
        self.window_path=Path(result_path).with_suffix('.episode_windows.jsonl')
        for path in (self.raw_path,self.window_path):
            if path.exists():
                raise FileExistsError('Refuse to overwrite/reuse episode journal '+str(path))
            path.parent.mkdir(parents=True,exist_ok=True)
        self.raw=self.raw_path.open('x',encoding='utf-8')
        self.output=self.window_path.open('x',encoding='utf-8')
        self.next_index=1
        self.pending={w:[] for w in windows}
        self.closed=False

    def capture(self,tracker, *,vector_step:int,policy_version:int)->int:
        if self.closed:raise RuntimeError('EpisodeWindowJournal is closed')
        indices=list(getattr(tracker,'last_completed_env_ids',[]))
        if not indices:return 0
        reasons=getattr(tracker,'last_completed_termination_masks',None)
        if reasons is not None and len(reasons)!=len(indices):
            raise RuntimeError('Termination reasons / completed envs length mismatch')
        records=tracker.records
        start=self.next_index-1
        end=len(records['return'])
        if end-start!=len(indices):
            raise RuntimeError('Episode count does not match environment IDs')
        keys=tuple(k for k in METRICS if k in records)
        if any(len(records[k])!=end for k in keys):
            raise RuntimeError('Completed episode metric length mismatch')
        for offset,env_id in enumerate(indices):
            if type(env_id) is not int or not 0<=env_id<self.envs:
                raise ValueError('Invalid done environment ID')
            idx=start+offset
            row={'schema':'V190_COMPLETED_EPISODE_V1',
                 'episode_index':idx+1,'env_id':env_id,
                 'vector_step':int(vector_step),
                 'true_transition_count':int(vector_step)*self.envs,
                 'policy_version':int(policy_version)}
            row.update({key:_finite(records[key][idx]) for key in keys})
            if reasons is not None:
                row['termination_reason_mask']=int(reasons[offset])
                row['episode_start_vector_step']=int(vector_step)-int(row['length'])+1
                if row['episode_start_vector_step']<1:
                    raise ValueError('Episode start step inferred before training began')
            self.raw.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
            for window,pending in self.pending.items():
                pending.append(row)
                if len(pending)==window:
                    self.output.write(json.dumps(aggregate(pending,window=window),allow_nan=False,separators=(',',':'))+'\n')
                    pending.clear()
        self.raw.flush()
        self.output.flush()
        self.next_index=end+1
        return len(indices)

    def close(self)->None:
        if self.closed:return
        for window,pending in self.pending.items():
            if pending:
                self.output.write(json.dumps(aggregate(pending,window=window),allow_nan=False,separators=(',',':'))+'\n')
                pending.clear()
        self.raw.flush();self.output.flush()
        self.raw.close();self.output.close();self.closed=True


def start_for_training(args, result:dict):
    """Source-only opt-in. Never changes learner or episode termination."""
    if not getattr(args,'episode_raw_logging',False):
        return None
    journal=EpisodeWindowJournal(args.output,
        windows=windows_from_string(args.episode_window_sizes),envs=args.envs)
    result['v190_episode_observability']={
        'schema':'V190_COMPLETED_EPISODE_V1',
        'raw_journal':str(journal.raw_path),
        'window_journal':str(journal.window_path),
        'windows':list(journal.windows),
    }
    return journal



def rebuild(raw_path:Path,*,windows:tuple[int,...])->list[dict]:
    """Reaggregate from raw JSONL after training, allowing arbitrary windows."""
    output=[]
    pending={w:[] for w in windows}
    last=0
    with Path(raw_path).open(encoding='utf-8') as source:
        for text in source:
            if not text.strip():continue
            row=json.loads(text)
            if row.get('schema')!='V190_COMPLETED_EPISODE_V1' or row['episode_index']!=last+1:
                raise ValueError('Missing, duplicated or reordered raw episode')
            if row['true_transition_count']<1 or row['vector_step']<1:
                raise ValueError('Invalid raw episode step')
            last+=1
            for window,bucket in pending.items():
                bucket.append(row)
                if len(bucket)==window:
                    output.append(aggregate(bucket,window=window))
                    bucket.clear()
    if last==0:raise ValueError('No completed episodes')
    for window,bucket in pending.items():
        if bucket:output.append(aggregate(bucket,window=window))
    return sorted(output,key=lambda r:(r['window'],r['episode_end']))


def main(argv=None):
    parser=argparse.ArgumentParser(description='Rebuild window metrics WITHOUT retraining')
    parser.add_argument('--episodes',type=Path,required=True)
    parser.add_argument('--windows',default='32,64,128')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.output.exists():parser.error('Refuse to overwrite existing aggregate output')
    result=rebuild(args.episodes,windows=windows_from_string(args.windows))
    with args.output.open('x',encoding='utf-8') as handle:
        for row in result:handle.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps({'windows':args.windows,'rows':len(result),'output':str(args.output)}))


if __name__=='__main__':main()
