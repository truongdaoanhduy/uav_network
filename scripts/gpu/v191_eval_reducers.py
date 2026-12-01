"""Lossless Val100/Test1000 exports, paired-world IDs and user-chosen MA plots.

The original EVAL episode_records are retained unmodified in HF ZIPs.
This module only creates derived checkpoint/episode rows; moving average is
visualization, never an additional measured evaluation checkpoint.
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path

from scripts.gpu.v191_telemetry_reducers import rows,put,finite


def eval_records(src:Path,output:Path,*,phase:str,smooth:tuple[int,...])->dict:
    if phase not in ('validation','test'):raise ValueError('Unsupported evaluation phase')
    count=0;last_step=-1;seed_base=None;columns=None
    curves={n:{} for n in smooth}
    raw_count=0
    with ((output/(phase+'_checkpoints.jsonl')).open('x') as ck,
          (output/(phase+'_episodes.jsonl')).open('x') as ep,
          (output/(phase+'_display_smoothing.jsonl')).open('x') as sm):
        for record in rows(src):
            ev=record.get('evaluation',{})
            step=int(record.get('vector_step',-1))
            n=int(ev.get('completed_episodes',0))
            seed=int(ev.get('eval_seed',-1))
            if n<1 or step<=last_step or ev.get('deterministic') is not True or seed<0:
                raise ValueError('Invalid deterministic evaluation checkpoint')
            if phase=='validation' and (seed_base is not None and seed!=seed_base):
                raise ValueError('Validation checkpoints do not use a paired seed bank')
            if phase=='test' and count>0:raise ValueError('Final test must have one checkpoint')
            if seed_base is None:seed_base=seed
            original=ev.get('episode_records')
            if not isinstance(original,dict) or 'return' not in original:
                raise ValueError('Evaluation missing per-episode raw records')
            metric_names=tuple(sorted(original))
            if columns is not None and metric_names!=columns:raise ValueError('Eval raw metric schema drift')
            columns=metric_names
            if any(not isinstance(v,list) or len(v)!=n for v in original.values()):
                raise ValueError('Per-episode evaluation metric count mismatch')
            metrics=ev.get('metrics',{})
            ckpt={'phase':phase,'vector_step':step,
                  'true_transition_count':int(record['true_transition_count']),
                  'completed_episodes':n,'eval_seed_bank_start':seed,
                  'checkpoint_sha256':record.get('model_snapshot_sha256'),
                  'paired_same_seed_bank':bool(record.get('comparison_paired',False)),
                  'source':record.get('source'),'metrics':metrics}
            if phase=='validation' and ckpt['paired_same_seed_bank'] is not True:
                raise ValueError('Validation checkpoint not paired')
            for name in metric_names:
                values=[finite(x) for x in original[name]]
                if name not in metrics or int(metrics[name].get('count',-1))!=n:
                    raise ValueError('Missing/n-invalid EVAL mean source: '+name)
                mean=math.fsum(values)/n
                if not math.isclose(mean,finite(metrics[name]['mean']),rel_tol=3e-5,abs_tol=3e-5):
                    raise ValueError('EVAL statistic inconsistent with raw episode records: '+name)
            put(ck,ckpt)
            for i in range(n):
                put(ep,{'phase':phase,'vector_step':step,
                        'checkpoint_sha256':ckpt['checkpoint_sha256'],
                        'eval_seed_bank_start':seed,'world_index':i,
                        'metrics':{k:finite(original[k][i]) for k in metric_names}})
            for window in smooth:
                for name in metric_names:
                    series=curves[window].setdefault(name,deque(maxlen=window))
                    series.append(finite(metrics[name]['mean']))
                put(sm,{'phase':phase,'method':'DISPLAY_ONLY_TRAILING_MEAN_NOT_EVAL_DATA',
                        'window':window,'vector_step':step,
                        'points_available':min(count+1,window),
                        'mean':{name:math.fsum(q)/len(q) for name,q in curves[window].items()}})
            count+=1;last_step=step;raw_count+=n
    if not count:raise ValueError('No '+phase+' evaluations')
    return dict(checkpoints=count,individual_evaluations=raw_count,
                last_checkpoint=last_step,paired_seed_base=seed_base,
                eval_metrics=list(columns),smoothing_choices=list(smooth))
