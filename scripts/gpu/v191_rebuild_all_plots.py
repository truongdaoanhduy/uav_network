#!/usr/bin/env python3
"""V191 raw-first offline TRAINING/EVAL graph datasets, free choice of windows.

This NEVER trains, opens a CUDA runtime, writes W&B or modifies HF archives.
Use different --out directory to experiment with any future plot transform.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

from scripts.gpu.v190_episode_observability import windows_from_string
from scripts.gpu.v191_hf_raw_restore import restore_from_hf
from scripts.gpu.v191_eval_reducers import eval_records
from scripts.gpu.v191_telemetry_reducers import episodes,reward,optimizer,rows

REQUIRED=('episodes','reward','optimizer','validation','progress')


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--raw-dir',type=Path,help='Existing run directory with result.*.jsonl')
    source.add_argument('--hf-run-id',help='Restore immutable HF JSONL ZIPs for an EXISTING run')
    p.add_argument('--hf-repo',default='duy95/uav-search-diagnostics')
    p.add_argument('--scenario-label',default='v157')
    p.add_argument('--algorithm',choices=('matd3','masac'),default='matd3')
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--out',type=Path,required=True,help='NEW output folder; never overwritten')
    p.add_argument('--episode-windows',default='32,64,128')
    p.add_argument('--episode-samples',default='1,32,64')
    p.add_argument('--step-windows',default='1,4,16')
    p.add_argument('--optimizer-windows',default='1,8,32')
    p.add_argument('--eval-smoothing',default='1,5')
    p.add_argument('--allow-no-test',action='store_true',help='Only for intentionally incomplete fullflow')
    a=p.parse_args(argv)
    for name in ('episode_windows','episode_samples','step_windows','optimizer_windows','eval_smoothing'):
        try:setattr(a,name,windows_from_string(getattr(a,name)))
        except ValueError as exc:p.error(f'{name}: {exc}')
    if a.out.exists():p.error('Output directory already exists; refuse destructive overwrite')
    if a.hf_run_id and not a.hf_run_id.replace('-','').replace('_','').isalnum():
        p.error('Bad W&B run ID')
    return a


def file_sha(path:Path)->str:
    sha=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):sha.update(block)
    return sha.hexdigest()


def check_progress(path:Path)->dict:
    last=-1;step=0;rows_seen=0;transitions=-1
    for rec in rows(path):
        v=int(rec.get('vector_step',-1))
        if v<=step:raise ValueError('Progress log reordered/duplicate vector step')
        step=v;last=int(rec.get('training_episodes_completed',-1))
        transitions=int(rec.get('true_transition_count',-1))
        if last<0:raise ValueError('Progress lacks completed episode count')
        rows_seen+=1
    if rows_seen<1:raise ValueError('No progress records')
    return dict(steps=step,episodes=last,rows=rows_seen,transitions=transitions)


def execute(a)->dict:
    a.out.mkdir(parents=True,exist_ok=False)
    # In case of interruption, the directory is deliberately left WITHOUT
    # COMPLETE.json; a partial result must never look like a valid analysis.
    if a.raw_dir:
        src=Path(a.raw_dir).resolve()
        if not src.is_dir():raise FileNotFoundError('Raw directory not found')
        def file(k):return src/('result.'+k+'.jsonl')
        result_file=src/'result.json'
    else:
        src=a.out/'restored_immutable_hf'
        src.mkdir()
        restore_from_hf(a.hf_repo,a.hf_run_id,a.scenario_label,
                        a.algorithm,a.seed,src)
        def file(k):return src/(k+'.jsonl')
        result_file=src/'result.json' # HF exports provenance in progress journal.
    for key in REQUIRED:
        if not file(key).exists():raise FileNotFoundError('Missing required original '+key+' telemetry')
    if not file('test').exists() and not a.allow_no_test:
        raise FileNotFoundError('Missing held-out Test1000; --allow-no-test only for partial run')
    expected=check_progress(file('progress'))
    if result_file.exists():
        final=json.loads(result_file.read_text())
        for key,p in (('world_steps','steps'),('training_episodes_completed','episodes')):
            if int(final[key])!=expected[p]:raise ValueError('Final result vs progress count mismatch: '+key)
    data={}
    data['reward']=reward(file('reward'),a.step_windows,a.out)
    if (data['reward']['reward_steps']!=expected['steps'] or
        data['reward']['reward_steps']*data['reward']['envs']!=expected['transitions']):
        raise ValueError('Missing or inconsistent per-vector-step reward tail')
    data['training']=episodes(file('episodes'),a.episode_windows,a.episode_samples,
                              a.out,envs=data['reward']['envs'])
    if data['training']['episodes']!=expected['episodes']:
        raise ValueError('Missing end of completed-episode raw journal')
    data['optimizer']=optimizer(file('optimizer'),a.optimizer_windows,a.out)
    if result_file.exists() and data['optimizer']['optimizer_updates']!=int(final['updates']):
        raise ValueError('Missing end of per-update optimizer journal')
    if data['optimizer']['optimizer_last_step']!=expected['steps']:
        raise ValueError('Optimizer update journal missing the terminal training step')
    data['validation']=eval_records(file('validation'),a.out,
                                    phase='validation',smooth=a.eval_smoothing)
    if file('test').exists():
        data['test']=eval_records(file('test'),a.out,phase='test',smooth=a.eval_smoothing)
    else:data['test']={'missing':True}
    if file('episode_windows').is_file():
        # This stream is a convenience cache: raw episode data remain the source
        # of truth for all future window and sample selections.
        data['precomputed_windows_sha256']=file_sha(file('episode_windows'))
    raw={k:{'sha256':file_sha(file(k)),'bytes':file(k).stat().st_size}
         for k in (*REQUIRED,'test') if file(k).is_file()}
    derived={p.name:{'sha256':file_sha(p),'bytes':p.stat().st_size}
             for p in a.out.glob('*.jsonl')}
    report={'schema':'V191_RAW_FIRST_COMPLETE_V1',
            'all_available_raw_inputs_verified':True,
            'raw_inputs':raw,'derived_files':derived,
            'windows':{k:list(getattr(a,k)) for k in (
                'episode_windows','episode_samples','step_windows','optimizer_windows','eval_smoothing')},
            'counts':data,'progress_final':expected,
            'semantics':{'episode_sample':'actual selected episode, not a mean',
                         'episode_window':'mean/std of completed episodes in nonoverlapping buckets',
                         'reward_step_window':'summary of all env-step reward observations, not episodic return',
                         'eval_display_smoothing':'aesthetic only, not extra checkpoint measurements',
                         'eval_seed':'paired bank start plus world index; do not assume individual seed derivation'},
            'not_captured':'Per-UAV paths, all per-env step rewards, radio packets, raw observations, raw gradient tensors and replay transitions are NOT saved by this lightweight telemetry.'}
    (a.out/'COMPLETE.json').write_text(json.dumps(report,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    return report


def main(argv=None):
    a=parse(argv)
    report=execute(a)
    print(json.dumps({'status':'COMPLETE','output':str(a.out),
        'counts':report['counts'],'manifest':str(a.out/'COMPLETE.json')},ensure_ascii=False))


if __name__=='__main__':main()
