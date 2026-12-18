"""Concurrent per-GPU workers with verified, resumable wave outputs."""
from __future__ import annotations
import json
import hashlib
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from scripts.eval_pool4000.schedule import plan_assignments,choose_devices,POOL_ENVS
from scripts.eval_pool4000.worker import request_digest

ROOT=Path(__file__).resolve().parents[2]


def evaluation_source_digest(root=None):
    root=ROOT if root is None else Path(root)
    paths=sorted((root/'scripts/eval_pool4000').glob('*.py'))
    paths.append(root/'scripts/v419_deferred_val100_test1000.py')
    paths.extend(sorted((root/'baselines_clean').glob('*.py')))
    h=hashlib.sha256()
    for path in paths:
        h.update(path.relative_to(root).as_posix().encode()+b'\0'+path.read_bytes())
    return h.hexdigest()


def pool_enabled(args):
    mode=getattr(args,'eval_backend','sequential')
    if mode not in ('auto','sequential','pool4000'):raise ValueError('Unknown evaluation backend')
    cuda=str(args.device).startswith('cuda')
    if mode in ('pool4000',) and not cuda:raise ValueError('Pooled evaluation requires a CUDA device')
    return mode in ('pool4000',) or (mode=='auto' and cuda)


def test_batch_envs(args):
    from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
    if getattr(args,'seed_protocol',None)==PROTOCOL:return args.test_episodes
    return args.test_episodes if pool_enabled(args) else args.eval_batch_envs



def heldout_device(args):
    """Use the first selected GPU for the one-batch held-out evaluation."""
    if not pool_enabled(args):return args.device
    import torch
    devices=choose_devices(getattr(args,'gpu_devices','auto'),torch.cuda.device_count())
    return f'cuda:{devices[0]}'


def run_concurrent(jobs, *, cache_paths=None):
    """Launch every GPU before waiting. Terminate and reap siblings on any failure."""
    if cache_paths is not None and len(cache_paths)!=len(jobs):
        raise ValueError('One cache path is required per worker')
    processes=[]
    try:
        for index,(command,log_path) in enumerate(jobs):
            log_path.parent.mkdir(parents=True,exist_ok=True)
            env=os.environ.copy()
            cache=(log_path.resolve().with_suffix('.warp_cache') if cache_paths is None
                   else Path(cache_paths[index]).resolve())
            env['WARP_CACHE_PATH']=str(cache)
            with log_path.open('ab') as log:
                proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                      start_new_session=True)
            processes.append((proc,log_path))
        while True:
            states=[p.poll() for p,_ in processes]
            if any(code is not None and code!=0 for code in states):
                failed=[str(path) for (p,path),code in zip(processes,states) if code not in (0,None)]
                raise RuntimeError('Evaluation GPU worker failed; logs: '+', '.join(failed))
            if all(code==0 for code in states):return
            time.sleep(.1)
    finally:
        # Each worker owns a session. The leader may already have exited while
        # a compiler/helper child still runs, so signal the group regardless.
        for proc,_ in processes:
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
        deadline=time.monotonic()+5
        for proc,_ in processes:
            try:proc.wait(timeout=max(0.,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:pass
        for proc,_ in processes:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            proc.wait()


def verify_worker(result,request):
    from scripts.v419_deferred_val100_test1000 import _verify_aggregates
    from baselines_clean.evaluation_seed_bank_v420 import validate_seed_bank
    if (result.get('schema')!='V421_POOL_WORKER_1' or
            result.get('request_digest')!=request_digest(request) or
            result.get('allocated_envs')!=request['allocated_envs'] or
            result.get('active_envs')!=100*len(request['jobs']) or
            len(result.get('results',[]))!=len(request['jobs'])):
        raise ValueError('Pool worker identity/shape mismatch')
    if result.get('evaluation_source_digest')!=request['evaluation_source_digest']:
        raise ValueError('Pool evaluator implementation digest mismatch')
    from baselines_clean.policy_contact_v421 import verify_policy_contact
    ref_maps=None
    for slot,(row,job) in enumerate(zip(result['results'],request['jobs'])):
        verify_policy_contact(row,request['bank'])
        snap=job['snapshot']
        if (row.get('vector_step')!=snap['vector_step'] or
                row.get('actor_sha256')!=snap['sha256'] or
                row.get('eval_seed_base')!=request['seed'] or
                row.get('requested_episodes')!=100 or
                row.get('paired_seed_bank') is not True or
                row.get('deterministic') is not True):
            raise ValueError('Pool worker checkpoint identity mismatch')
        if row.get('evaluation_source_digest')!=request['evaluation_source_digest']:
            raise ValueError('Pool checkpoint evaluator implementation digest mismatch')
        _verify_aggregates(row,expected_count=100)
        validate_seed_bank(row,request['seed'],100,batch_envs=100)
        if 'case_map_sha256' in row:
            if ref_maps is None:ref_maps=row['case_map_sha256']
            elif row['case_map_sha256']!=ref_maps:raise ValueError('Pool worker case_map_sha256 drift across slots')
        if row.get('seed_protocol')!=request.get('seed_protocol'):
            raise ValueError('Pool worker evaluation seed protocol mismatch')
        records=row['metrics']['episode_records']
        if [r.get('pool_world_id') for r in records]!=list(range(slot*100,(slot+1)*100)):
            raise ValueError('Pool worker mixed checkpoint cohort records')
    return result['results']


def evaluate_validation_pool(*,bank,jobs,output_dir,gpu_spec='auto',seed_protocol=None):
    import torch
    from scripts.v419_deferred_val100_test1000 import VAL_SEED,_source_check
    from baselines_clean.v419_actor_bank import _atomic_json
    _source_check(bank)
    if not jobs:return {}
    devices=choose_devices(gpu_spec,torch.cuda.device_count())
    plan=plan_assignments(len(jobs),devices)
    root=Path(output_dir)/'pool4000'
    root.mkdir(parents=True,exist_ok=True)
    plan_data=dict(schema='V421_POOL4000_PLAN_1',allocated_envs_per_gpu=POOL_ENVS,
        episodes_per_checkpoint=100,gpu_devices=devices,
        assignments=[asdict(a) for a in plan],
        jobs=[dict(vector_step=j['snapshot']['vector_step'],sha256=j['snapshot']['sha256'],
                   origin=j['origin']) for j in jobs])
    # Content-addressed plans allow resuming with fewer pending snapshots.
    _atomic_json(root/('plan_'+request_digest(plan_data)[:16]+'.json'),plan_data)
    source_digest=evaluation_source_digest()
    collected={}
    for wave in sorted(set(a.wave for a in plan)):
        workers=[];commands=[];cache_paths=[]
        for assignment in (a for a in plan if a.wave==wave):
            subset=jobs[assignment.first_checkpoint:
                        assignment.first_checkpoint+assignment.checkpoint_count]
            request=dict(bank=bank,jobs=subset,seed=VAL_SEED,
                evaluation_source_digest=source_digest,
                device=f'cuda:{assignment.gpu}',allocated_envs=assignment.allocated_envs,cohort_size=100,
                seed_bank_dir=str(root/'case_banks'))
            if seed_protocol is not None:request['seed_protocol']=seed_protocol
            stem=f'wave{wave:04d}_gpu{assignment.gpu:02d}_{request_digest(request)[:16]}'
            request_path=root/(stem+'.request.json')
            result_path=root/(stem+'.result.json')
            workers.append((request,result_path))
            if result_path.exists():
                from scripts.eval_pool4000.cache_recovery_v421 import reusable_worker_cache
                if reusable_worker_cache(result_path,request,verify_worker):
                    continue
            _atomic_json(request_path,request)
            cache_paths.append(root/'kernel_cache'/f'gpu{assignment.gpu:02d}_{source_digest[:16]}')
            commands.append(([sys.executable,'-m','scripts.eval_pool4000.worker',
                '--request',str(request_path),'--output',str(result_path)],root/(stem+'.log')))
        run_concurrent(commands,cache_paths=cache_paths)
        for request,path in workers:
            results=verify_worker(json.loads(path.read_text()),request)
            for row in results:
                key=row['actor_sha256']
                if key in collected:raise ValueError('Duplicate checkpoint in pool results')
                collected[key]=row
    if len(collected)!=len(jobs):raise RuntimeError('Missing pool validation results')
    return collected
