"""V193: two *concurrent* 4096-world Warp GPU checkpoint cohorts.

GPU 0: 1..4000 = 40 complete 100-world checkpoint cohorts; slots 4001..4096
unused. GPU 1: global slots 4097..8096 = 40 further complete 100-world
cohorts; global 8097..8192 unused. Additional checkpoints use another wave.
Each checkpoint is a *different world cohort*: UNPAIRED, never use to choose best.
Paired Val100 and independent heldout Test1000 remain authoritative.

Only the existing V174 CUDA pool kernel runs on GPU; this supervisor is CPU.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
GPU_CAPACITY=4096
GROUP_SIZE=100
DEVICES=(0,1)
COHORTS_PER_GPU=GPU_CAPACITY//GROUP_SIZE  # 40; unused 96 on each GPU
COHORTS_PER_ROUND=len(DEVICES)*COHORTS_PER_GPU
SCHEMA='V193_DUAL_GPU_UNPAIRED_POOL_V1'


@dataclass(frozen=True)
class Assignment:
    checkpoint:Path
    checkpoint_index:int
    round:int
    gpu:int
    local_start:int
    local_end:int
    global_start:int
    global_end:int

    def as_dict(self):
        return dict(checkpoint=str(self.checkpoint),checkpoint_index=self.checkpoint_index,
            round=self.round,gpu=self.gpu,device=f'cuda:{self.gpu}',
            local_env_slot_first=self.local_start,local_env_slot_last=self.local_end,
            global_env_slot_first=self.global_start,global_env_slot_last=self.global_end,
            expected_episodes=GROUP_SIZE,comparison_paired=False)


def make_plan(checkpoints:list[Path])->list[list[list[Assignment]]]:
    paths=[Path(x) for x in checkpoints]
    if not paths or len({str(p.resolve()) for p in paths})!=len(paths):
        raise ValueError('Need unique checkpoint paths, in exact training snapshot order')
    rounds=[]
    for rank,checkpoint in enumerate(paths):
        r=rank//COHORTS_PER_ROUND
        gpu=(rank%COHORTS_PER_ROUND)//COHORTS_PER_GPU
        slot=rank%COHORTS_PER_GPU
        lo=slot*GROUP_SIZE+1
        hi=lo+GROUP_SIZE-1
        global_lo=gpu*GPU_CAPACITY+lo
        global_hi=gpu*GPU_CAPACITY+hi
        if r==len(rounds):rounds.append([[],[]])
        rounds[r][gpu].append(Assignment(checkpoint,rank+1,r,gpu,lo,hi,global_lo,global_hi))
    if [a.checkpoint for rd in rounds for gpu in rd for a in gpu]!=paths:
        # The above flattening orders GPU0 then GPU1 *within each round*.
        raise RuntimeError('Non-monotone checkpoint plan')
    return rounds


def plan_json(rounds):
    return [{
        'round':i,'gpu_0':{'allocated_worlds':GPU_CAPACITY,
            'active_worlds':len(rd[0])*GROUP_SIZE,
            'unused_worlds':GPU_CAPACITY-len(rd[0])*GROUP_SIZE,
            'groups':[a.as_dict() for a in rd[0]]},
        'gpu_1':{'allocated_worlds':GPU_CAPACITY,
            'active_worlds':len(rd[1])*GROUP_SIZE,
            'unused_worlds':GPU_CAPACITY-len(rd[1])*GROUP_SIZE,
            'groups':[a.as_dict() for a in rd[1]]}
    } for i,rd in enumerate(rounds)]


def worker_seed(base:int,round_index:int,gpu:int)->int:
    seed=base+round_index*20000+gpu*10000
    if not 0<=seed<=2**31-1-10000:
        raise ValueError('GPU world seed out of supported bounds')
    return seed


def command(assignments:list[Assignment],*,seed:int,algorithm:str,output:Path,
            device:str,python:str=sys.executable,smoke_steps:int=0)->list[str]:
    if not assignments or len(assignments)>COHORTS_PER_GPU:
        raise ValueError('Worker must receive 1..40 complete checkpoint groups')
    cmd=[python,str(ROOT/'scripts/gpu/v174_checkpoint_pool_eval.py'),
         '--algorithm',algorithm,'--capacity',str(GPU_CAPACITY),
         '--group-size',str(GROUP_SIZE),'--split','validation',
         '--eval-seed',str(seed),'--device',device,
         '--output',str(output),'--checkpoints',
         *(str(a.checkpoint) for a in assignments)]
    if smoke_steps:
        cmd.extend(['--smoke-steps',str(smoke_steps),'--allow-incomplete-smoke'])
    return cmd


def _sha_file(path:Path)->str:
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def verify_worker(data:dict,assigned:list[Assignment],*,seed:int,
                  smoke_steps:int=0)->list[dict]:
    expected_status='INCOMPLETE_SMOKE' if smoke_steps else 'COMPLETE'
    if (data.get('schema')!='V174_UNPAIRED_CHECKPOINT_POOL'
        or data.get('status')!=expected_status
        or data.get('checkpoint_count')!=len(assigned)
        or data.get('split')!='validation'
        or len(data.get('waves',[]))!=1):
        raise ValueError('Worker status/schema or checkpoint count not verified')
    wave=data['waves'][0]
    if (wave.get('eval_seed')!=seed or wave.get('allocated_worlds')!=GPU_CAPACITY
        or wave.get('active_worlds')!=len(assigned)*GROUP_SIZE
        or wave.get('unused_worlds')!=GPU_CAPACITY-len(assigned)*GROUP_SIZE
        or wave.get('comparison_paired') is not False
        or wave.get('valid_for_checkpoint_selection') is not False
        or len(wave.get('groups',[]))!=len(assigned)):
        raise ValueError('Worker evaluated different worlds or pairing semantics')
    from scripts.gpu.episode_metrics_v87 import CompletedEpisodeTracker
    required=set(CompletedEpisodeTracker(1).records)
    rows=[]
    for actual,expect in zip(wave['groups'],assigned):
        if Path(actual['checkpoint']).resolve()!=expect.checkpoint.resolve():
            raise ValueError('Worker checkpoint file mismatch')
        # Checkpoint numbering in V174 workers restarts at 1, not global rank.
        local_rank=(expect.checkpoint_index-1)%COHORTS_PER_GPU+1
        if (actual.get('checkpoint_index')!=local_rank
            or actual.get('env_slot_first')!=expect.local_start
            or actual.get('env_slot_last')!=expect.local_end
            or actual.get('group_size_requested')!=GROUP_SIZE
            or actual.get('expected_episodes')!=GROUP_SIZE):
            raise ValueError('Worker 100-world slot mapping drift')
        if actual.get('checkpoint_sha256')!=_sha_file(expect.checkpoint):
            raise ValueError('Worker actor checkpoint SHA256 mismatch')
        completed=int(actual.get('completed_episodes',-1))
        if (not smoke_steps and completed!=GROUP_SIZE) or (smoke_steps and not 0<=completed<=GROUP_SIZE):
            raise ValueError('Worker did not complete exactly its assigned episodes')
        records=actual.get('episode_records')
        if not isinstance(records,dict) or not isinstance(records.get('return'),list):
            raise ValueError('Worker missing raw per-episode evaluation results')
        if any(not isinstance(values,list) or len(values)!=completed for values in records.values()):
            raise ValueError('Worker missing per-episode metrics')
        slots=actual.get('episode_env_slot_1based')
        finish=actual.get('episode_completion_vector_step')
        reasons=actual.get('episode_termination_reason_mask')
        if (not isinstance(slots,list) or len(slots)!=completed or
            not isinstance(finish,list) or len(finish)!=completed or
            not isinstance(reasons,list) or len(reasons)!=completed):
            raise ValueError('Worker missing per-env completion provenance')
        if (len(set(slots))!=completed or
            any(type(x) is not int or not expect.local_start<=x<=expect.local_end for x in slots) or
            any(type(x) is not int or not 1<=x<=1000 for x in finish) or
            any(type(x) is not int or x<0 for x in reasons)):
            raise ValueError('Invalid/duplicated world env slot or completion information')
        metrics=actual.get('metric_summary')
        if (not isinstance(metrics,dict) or set(metrics)!=set(records)
            or not required.issubset(metrics)):
            raise ValueError('Worker missing original episodic metric fields')
        if any(m.get('count')!=completed for m in metrics.values()):
            raise ValueError('Worker summary metric count differs from raw episodes')
        for key,values in records.items():
            if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in values):
                raise ValueError('Nonfinite raw checkpoint episode metric: '+key)
            stats=metrics[key]
            if not all(isinstance(stats.get(k),(float,int)) and math.isfinite(stats[k])
                       for k in ('mean','std','min','max')):
                raise ValueError('Incomplete/nonfinite checkpoint statistics')
            if stats['std']<0 or stats['min']>stats['max']:
                raise ValueError('Invalid per-checkpoint metric range')
            if completed and not math.isclose(math.fsum(values)/completed,stats['mean'],
                                              abs_tol=1e-5,rel_tol=1e-6):
                raise ValueError('Checkpoint metric mean does not match raw episodes')
        row=dict(expect.as_dict(),checkpoint_sha256=actual['checkpoint_sha256'],
            eval_seed=seed,actual_episodes=completed,model_updates=actual['model_updates'],
            metric_summary=actual['metric_summary'],episode_records=records,
            episode_env_slot_local_1based=slots,
            episode_env_slot_global_1based=[expect.gpu*GPU_CAPACITY+x for x in slots],
            episode_completion_vector_step=finish,
            episode_termination_reason_mask=reasons,
            eligible_for_best_selection=False,source='V193_DUAL_GPU_UNPAIRED')
        rows.append(row)
    return rows


def run_round(assignments,*,algorithm:str,base_seed:int,output:Path,
              smoke_steps:int=0)->list[dict]:
    children=[]
    try:
        for gpu,groups in enumerate(assignments):
            if not groups:continue
            seed=worker_seed(base_seed,groups[0].round,gpu)
            name=f'{output.stem}.round{groups[0].round}.gpu{gpu}'
            worker_path=output.with_name(name+'.json')
            logfile=output.with_name(name+'.log')
            if worker_path.exists() or logfile.exists():
                raise FileExistsError('Refuse to reuse pool worker output: '+str(worker_path))
            logfile.parent.mkdir(parents=True,exist_ok=True)
            stream=logfile.open('x')
            cmd=command(groups,seed=seed,algorithm=algorithm,output=worker_path,
                        device=f'cuda:{gpu}',smoke_steps=smoke_steps)
            try:
                proc=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            except BaseException:
                stream.close()
                raise
            children.append((proc,stream,worker_path,groups,seed))
        while any(proc.poll() is None for proc,*_ in children):
            if any(proc.poll() not in (None,0) for proc,*_ in children):
                raise RuntimeError('A GPU pool worker failed; canceling sibling GPU')
            time.sleep(.2)
        rows=[]
        for proc,_,path,groups,seed in children:
            if proc.wait()!=0:raise RuntimeError('GPU pool worker exited nonzero: '+str(path))
            rows.extend(verify_worker(json.loads(path.read_text()),groups,seed=seed,
                                      smoke_steps=smoke_steps))
        return sorted(rows,key=lambda r:r['checkpoint_index'])
    except BaseException:
        for proc,*_ in children:
            if proc.poll() is None:proc.terminate()
        for proc,*_ in children:
            if proc.poll() is None:
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
        raise
    finally:
        for _,stream,*_ in children:stream.close()


def _load_paths(args):
    if args.actor_bank:
        from scripts.gpu.v176_actor_bank import read_manifest
        bank=Path(args.actor_bank)
        manifest=read_manifest(bank)
        if manifest['algorithm']!=args.algorithm:
            raise ValueError('Algorithm differs from immutable actor manifest')
        return [bank/r['file'] for r in manifest['snapshots']]
    return list(args.checkpoints)


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--actor-bank',type=Path)
    source.add_argument('--checkpoints',nargs='+',type=Path)
    p.add_argument('--algorithm',choices=('matd3','masac'),required=True)
    p.add_argument('--eval-seed',type=int,default=344044)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--smoke-steps',type=int,default=0)
    p.add_argument('--allow-incomplete-smoke',action='store_true')
    a=p.parse_args(argv)
    if not 0<=a.eval_seed<=2**31-1-1000000 or a.smoke_steps<0 or a.smoke_steps>1000:
        p.error('Invalid GPU pool seed or smoke length')
    if a.smoke_steps and not a.allow_incomplete_smoke:
        p.error('Smoke must be explicitly marked incomplete')
    if a.output.exists() or a.output.with_suffix('.jsonl').exists():
        p.error('Refuse overwrite of previous dual pool outputs')
    return a


def execute(args):
    paths=_load_paths(args)
    rounds=make_plan(paths)
    plan=plan_json(rounds)
    if args.dry_run:
        return dict(schema=SCHEMA,status='PLAN_ONLY',checkpoint_count=len(paths),
                    world_slots_total=2*GPU_CAPACITY,groups_per_gpu=COHORTS_PER_GPU,
                    group_size=GROUP_SIZE,rounds=plan,
                    paired=False,valid_for_checkpoint_selection=False)
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()<2:
        raise RuntimeError('Dual GPU pool requires BOTH cuda:0 and cuda:1')
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError('Actor checkpoint missing from frozen bank')
    data=[]
    for rd in rounds:
        data.extend(run_round(rd,algorithm=args.algorithm,base_seed=args.eval_seed,
                              output=args.output,smoke_steps=args.smoke_steps))
    if [r['checkpoint_index'] for r in data]!=list(range(1,len(paths)+1)):
        raise RuntimeError('Missing, duplicate or shuffled checkpoint in dual pool')
    if any(r['actual_episodes']!=GROUP_SIZE for r in data) and not args.smoke_steps:
        raise RuntimeError('Incomplete Val100 cohort in dual GPU pool')
    status='INCOMPLETE_SMOKE' if args.smoke_steps else 'COMPLETE'
    report=dict(schema=SCHEMA,status=status,paired=False,
                valid_for_checkpoint_selection=False,
                note='Unpaired GPU cohorts cannot select best; canonical paired Val100/Test1000 unchanged',
                gpu_devices=['cuda:0','cuda:1'],allocated_envs_per_gpu=GPU_CAPACITY,
                allocated_world_slots_total=GPU_CAPACITY*2,
                checkpoint_count=len(paths),group_size=GROUP_SIZE,
                completed_episodes=sum(r['actual_episodes'] for r in data),
                expected_episodes=len(paths)*GROUP_SIZE,rounds=plan,
                checkpoints=data)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with args.output.with_suffix('.jsonl').open('x') as f:
        for row in data:f.write(json.dumps(row,allow_nan=False)+'\n')
    return report


def main(argv=None)->int:
    args=parse_args(argv)
    out=execute(args)
    print(json.dumps(dict(schema=SCHEMA,status=out['status'],
        checkpoint_count=out['checkpoint_count'],
        expected_episodes=out.get('expected_episodes'),
        completed_episodes=out.get('completed_episodes'),
        output=str(args.output),rounds=len(out['rounds'])),indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
