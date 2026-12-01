"""V193 two physical 4096-env GPU lanes: no overlap, true 100/sample, no best leakage."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts.gpu.v193_dual_gpu_pool_eval import (
    make_plan,plan_json,command,verify_worker,parse_args,execute,worker_seed,
    GPU_CAPACITY,GROUP_SIZE,COHORTS_PER_GPU,
)
from scripts.gpu.v176_deferred_launch import parse_args as parse_full,plan as plan_full
from scripts.gpu import v174_tracking


def paths(n):return [Path(f'/fake-models/actor_{i:03d}.pt') for i in range(1,n+1)]


@pytest.mark.parametrize('n,round_sizes',[
    (1,[(1,0)]),(40,[(40,0)]),(41,[(40,1)]),(51,[(40,11)]),
    (79,[(40,39)]),(80,[(40,40)]),(81,[(40,40),(1,0)]),
    (82,[(40,40),(2,0)]),(100,[(40,40),(20,0)]),
    (161,[(40,40),(40,40),(1,0)]),
])
def test_dual_4096_100slot_mapping_and_rounds(n,round_sizes):
    original=paths(n)
    rounds=make_plan(original)
    assert [(len(rd[0]),len(rd[1])) for rd in rounds]==round_sizes
    assigned=[a for rd in rounds for group in rd for a in group]
    assert [a.checkpoint for a in assigned]==original
    assert [a.checkpoint_index for a in assigned]==list(range(1,n+1))
    assert all(a.local_end-a.local_start+1==100 for a in assigned)
    assert all(a.global_end-a.global_start+1==100 for a in assigned)
    assert all(1<=a.global_start<=8192 for a in assigned)
    for r,rd in enumerate(rounds):
        for gpu in (0,1):
            group=rd[gpu]
            assert len(group)<=40
            assert [(a.local_start,a.local_end) for a in group]==[
                (i*100+1,(i+1)*100) for i in range(len(group))]
            assert [(a.global_start,a.global_end) for a in group]==[
                (gpu*4096+i*100+1,gpu*4096+(i+1)*100) for i in range(len(group))]
            assert len({i for a in group for i in range(a.global_start,a.global_end+1)})==len(group)*100
            assert all(a.round==r and a.gpu==gpu for a in group)
    pj=plan_json(rounds)
    assert all(group['allocated_worlds']==4096 and
               group['active_worlds']+group['unused_worlds']==4096
               for item in pj for group in (item['gpu_0'],item['gpu_1']))
    assert all(len(rd[0])<41 and len(rd[1])<41 for rd in rounds)


def test_51_checkpoints_explicit_user_env_examples():
    rd=make_plan(paths(51))[0]
    assert rd[0][0].checkpoint_index==1
    assert (rd[0][0].global_start,rd[0][0].global_end)==(1,100)
    assert (rd[0][1].global_start,rd[0][1].global_end)==(101,200)
    assert (rd[0][39].global_start,rd[0][39].global_end)==(3901,4000)
    assert (rd[1][0].global_start,rd[1][0].global_end)==(4097,4196)
    assert (rd[1][10].global_start,rd[1][10].global_end)==(5097,5196)
    assert plan_json([rd])[0]['gpu_0']['unused_worlds']==96
    assert plan_json([rd])[0]['gpu_1']['unused_worlds']==2996
    assert len(rd[0])*100+len(rd[1])*100==5100


def test_worker_commands_use_distinct_devices_and_random_seeds(tmp_path):
    rd=make_plan(paths(51))[0]
    for gpu in (0,1):
        c=command(rd[gpu],seed=worker_seed(344044,0,gpu),algorithm='matd3',
                  output=tmp_path/f'gpu{gpu}.json',device=f'cuda:{gpu}',python='python')
        assert c[c.index('--device')+1]==f'cuda:{gpu}'
        assert c[c.index('--capacity')+1]=='4096'
        assert c[c.index('--group-size')+1]=='100'
        assert len(c[c.index('--checkpoints')+1:])==len(rd[gpu])
    assert worker_seed(344044,0,0)!=worker_seed(344044,0,1)
    assert len({worker_seed(344044,i,g) for i in range(15) for g in (0,1)})==30
    with pytest.raises(ValueError):command(make_plan(paths(80))[0][0]+[rd[0][0]],
                   seed=344044,algorithm='matd3',output=tmp_path/'invalid.json',device='cuda:0')


def fake_worker(group,*,seed:int,complete=True):
    gs=[]
    for i,a in enumerate(group):
        data=b'test shared actor model bytes '+str(a.checkpoint_index).encode()
        a.checkpoint.parent.mkdir(parents=True,exist_ok=True)
        a.checkpoint.write_bytes(data)
        from scripts.gpu.episode_metrics_v87 import CompletedEpisodeTracker
        from scripts.gpu.episode_metrics_v87 import summarize_series
        count=100 if complete else 1
        records={name:([1.25]*count if name=='return' else [30.0]*count)
                 for name in CompletedEpisodeTracker(1).records}
        summary={name:summarize_series(values) for name,values in records.items()}
        gs.append(dict(checkpoint=str(a.checkpoint),checkpoint_index=i+1,
             checkpoint_sha256=hashlib.sha256(data).hexdigest(),
             env_slot_first=a.local_start,env_slot_last=a.local_end,
             group_size_requested=100,expected_episodes=100,
             completed_episodes=100 if complete else 1,
             model_updates=42,
             episode_env_slot_1based=list(range(a.local_start,a.local_start+count)),
             episode_completion_vector_step=[1000]*count,
             episode_termination_reason_mask=[8]*count,
             metric_summary=summary,episode_records=records))
    return dict(schema='V174_UNPAIRED_CHECKPOINT_POOL',
        checkpoint_count=len(group),split='validation',status='COMPLETE' if complete else 'INCOMPLETE_SMOKE',
        waves=[dict(eval_seed=seed,allocated_worlds=4096,
           active_worlds=len(group)*100,unused_worlds=4096-len(group)*100,
           comparison_paired=False,valid_for_checkpoint_selection=False,groups=gs)])


def test_worker_full100_verification_and_wandb_data_cannot_rank(tmp_path):
    ckpts=[tmp_path/f'actor{i}.pt' for i in range(41)]
    rd=make_plan(ckpts)[0]
    for gpu in (0,1):
        part=rd[gpu];seed=worker_seed(344044,0,gpu)
        verified=verify_worker(fake_worker(part,seed=seed),part,seed=seed)
        assert len(verified)==len(part)
        for item in verified:
            assert not item['comparison_paired']
            assert not item['eligible_for_best_selection']
            assert len(item['episode_records']['return'])==100
            w=v174_tracking.metrics('dual_gpu_pool',item,4096)
            assert w['diagnostic/unpaired_pool/return_mean']==1.25
            assert w['diagnostic/unpaired_pool/episode_count']==100
            assert 'validation/return/mean' not in w
    item=verify_worker(fake_worker(rd[1],seed=worker_seed(344044,0,1)),
                       rd[1],seed=worker_seed(344044,0,1))[0]
    for k,v in [('eligible_for_best_selection',True),('comparison_paired',True),('expected_episodes',96)]:
        bad={**item,k:v}
        with pytest.raises(ValueError):v174_tracking.metrics('dual_gpu_pool',bad,4096)


def test_worker_false_group_size_missing_sha_or_seed_fails(tmp_path):
    rd=make_plan([tmp_path/'actor.pt'])[0][0]
    data=fake_worker(rd,seed=344044)
    for mutation in ('wrong_seed','wrong_count','wrong_slot','wrong_sha','wrong_pairing'):
        bad=deepcopy(data)
        if mutation=='wrong_seed':bad['waves'][0]['eval_seed']=344045
        if mutation=='wrong_count':bad['waves'][0]['groups'][0]['completed_episodes']=96
        if mutation=='wrong_slot':bad['waves'][0]['groups'][0]['env_slot_last']=96
        if mutation=='wrong_sha':bad['waves'][0]['groups'][0]['checkpoint_sha256']='0'*64
        if mutation=='wrong_pairing':bad['waves'][0]['comparison_paired']=True
        with pytest.raises(ValueError):verify_worker(bad,rd,seed=344044)


@pytest.mark.parametrize('bad',('duplicate_world','out_of_bounds_world','missing_world','wrong_finish_step','negative_reason','mismatched_mean'))
def test_episode_to_environment_mapping_and_raw_metrics_fail_closed(tmp_path,bad):
    group=make_plan([tmp_path/'check.pt'])[0][0]
    source=fake_worker(group,seed=344044)
    item=source['waves'][0]['groups'][0]
    if bad=='duplicate_world':item['episode_env_slot_1based'][1]=item['episode_env_slot_1based'][0]
    if bad=='out_of_bounds_world':item['episode_env_slot_1based'][0]=4097
    if bad=='missing_world':item['episode_env_slot_1based'].pop()
    if bad=='wrong_finish_step':item['episode_completion_vector_step'][0]=1001
    if bad=='negative_reason':item['episode_termination_reason_mask'][0]=-1
    if bad=='mismatched_mean':item['metric_summary']['return']['mean']=1.0e6
    with pytest.raises(ValueError):verify_worker(source,group,seed=344044)


def test_only_incomplete_smoke_allowed_as_incomplete(tmp_path):
    rd=make_plan([tmp_path/'actor.pt'])[0][0]
    bad=fake_worker(rd,seed=344044,complete=False)
    with pytest.raises(ValueError):verify_worker(bad,rd,seed=344044)
    verified=verify_worker(bad,rd,seed=344044,smoke_steps=5)
    assert verified[0]['actual_episodes']==1
    assert verified[0]['eligible_for_best_selection'] is False


def test_fullflow_flag_is_optin_and_paired_val100_unchanged(tmp_path):
    base=['--algorithm','matd3','--runs-dir',str(tmp_path),'--offline-ok']
    normal=parse_full(base)
    no_pool=plan_full(normal,'matd3',tmp_path/'normal','v193nopool')
    assert no_pool['post_training_pool_command'] is None
    args=parse_full([*base,'--dual-gpu-pooled-eval','--parameter-sharing'])
    info=plan_full(args,'matd3',tmp_path/'pooled','v193pool')
    assert info['post_training_pool_command'] is not None
    assert '--actor-bank' in info['post_training_pool_command']
    assert info['post_training_pool_total_slots']==8192
    assert info['post_training_pool_gpu_devices']==['cuda:0','cuda:1']
    assert info['post_training_pool_paired'] is False
    assert info['post_training_pool_valid_for_best_selection'] is False
    assert info['post_training']['comparison_paired'] is True
    assert info['post_training']['validation_episodes_per_checkpoint']==100
    assert info['post_training']['test_episodes_best_only']==1000
    assert '--share-actor-parameters' in info['training_command']
    assert 'dual_gpu_pool' in v174_tracking.STREAMS


def test_cli_dry_run_requires_no_cuda_or_models(tmp_path):
    fake=paths(51)
    args=parse_args(['--checkpoints',*map(str,fake),'--algorithm','matd3',
                     '--output',str(tmp_path/'pool.json'),'--dry-run'])
    result=execute(args)
    assert result['status']=='PLAN_ONLY'
    assert result['world_slots_total']==8192
    assert result['checkpoint_count']==51
    assert not (tmp_path/'pool.json').exists()
    with pytest.raises(SystemExit):parse_args(['--checkpoints',str(fake[0]),
                 '--algorithm','matd3','--output',str(tmp_path/'pool.json'),
                 '--smoke-steps','3'])


def test_duplicate_checkpoint_and_seed_limit_fail_closed():
    with pytest.raises(ValueError):make_plan([])
    with pytest.raises(ValueError):make_plan([Path('a.pt'),Path('a.pt')])
    with pytest.raises(ValueError):worker_seed(2**31-1,0,1)


def test_run_round_launches_both_gpu_workers_concurrently(monkeypatch,tmp_path):
    import scripts.gpu.v193_dual_gpu_pool_eval as module
    ckpts=[tmp_path/f'actor{i}.pt' for i in range(41)]
    assigned=make_plan(ckpts)[0]
    spawned=[]

    class CompletedFakePopen:
        def __init__(self,cmd,**kwargs):
            self.cmd=cmd
            gpu=int(cmd[cmd.index('--device')+1].split(':')[1])
            seed=int(cmd[cmd.index('--eval-seed')+1])
            output=Path(cmd[cmd.index('--output')+1])
            output.write_text(json.dumps(fake_worker(assigned[gpu],seed=seed))+'\n')
            spawned.append(self)
        def poll(self):
            return 0 if len(spawned)==2 else None
        def wait(self,timeout=None):
            assert len(spawned)==2
            return 0
        def terminate(self):
            raise AssertionError('No healthy GPU worker should be terminated')

    monkeypatch.setattr(module.subprocess,'Popen',CompletedFakePopen)
    merged=module.run_round(assigned,algorithm='matd3',base_seed=344044,
                            output=tmp_path/'run.dual_gpu_pool.json')
    assert len(spawned)==2
    assert len(merged)==41
    assert [r['checkpoint_index'] for r in merged]==list(range(1,42))
    assert [r['gpu'] for r in merged]==[0]*40+[1]
    assert merged[40]['global_env_slot_first']==4097
    assert merged[40]['episode_env_slot_global_1based']==list(range(4097,4197))
    assert merged[40]['episode_env_slot_local_1based']==list(range(1,101))
    assert len(set(merged[40]['episode_env_slot_global_1based']))==100
    assert all(r['actual_episodes']==100 for r in merged)
    assert len(list(tmp_path.glob('*.round0.gpu*.log')))==2


def test_run_round_kills_surviving_gpu_when_other_gpu_fails(monkeypatch,tmp_path):
    import scripts.gpu.v193_dual_gpu_pool_eval as module
    assigned=make_plan([tmp_path/f'actor{i}.pt' for i in range(41)])[0]
    spawned=[]

    class BrokenFakePopen:
        def __init__(self,cmd,**kwargs):
            self.gpu=int(cmd[cmd.index('--device')+1].split(':')[1])
            self.stopped=False
            spawned.append(self)
        def poll(self):
            return 0 if self.stopped else (1 if self.gpu==1 else None)
        def terminate(self):self.stopped=True
        def wait(self,timeout=None):return 0 if self.stopped else (1 if self.gpu==1 else 0)
        def kill(self):self.stopped=True

    monkeypatch.setattr(module.subprocess,'Popen',BrokenFakePopen)
    with pytest.raises(RuntimeError,match='worker failed'):
        module.run_round(assigned,algorithm='matd3',base_seed=344044,
                         output=tmp_path/'run.dual_gpu_pool.json')
    assert len(spawned)==2
    assert spawned[0].stopped
    assert not (tmp_path/'run.dual_gpu_pool.json').exists()


def test_dual_gpu_pool_rows_are_archived_losslessly_to_hf_zip(tmp_path):
    import io,zipfile
    from scripts.gpu import v151_tracking
    ckpt=tmp_path/'actor.pt'
    assigned=make_plan([ckpt])[0][0]
    row=verify_worker(fake_worker(assigned,seed=344044),assigned,seed=344044)[0]
    raw=(json.dumps(row,allow_nan=False)+'\n').encode()
    archive=v151_tracking.archive('dual_gpu_pool',raw,0,len(raw),version='V193')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert z.read('dual_gpu_pool.jsonl')==raw
        manifest=json.loads(z.read('SHA256_MANIFEST.json'))
        assert manifest['raw_sha256']==hashlib.sha256(raw).hexdigest()
        assert manifest['rows']==1
    journal=v151_tracking.journal_path(tmp_path/'result.json','dual_gpu_pool')
    journal.write_bytes(raw)
    data,end,actual=v151_tracking.read_new(journal,0)
    assert data==[row] and end==len(raw) and actual==raw
    assert v174_tracking.metrics('dual_gpu_pool',row,4096)['diagnostic/unpaired_pool/return_mean']==1.25


def test_gpu_preflight_rejects_one_gpu_before_training(monkeypatch,tmp_path):
    from scripts.gpu import v176_deferred_launch as launcher
    args=launcher.parse_args(['--algorithm','matd3','--runs-dir',str(tmp_path),
                             '--execute','--offline-ok','--dual-gpu-pooled-eval'])
    monkeypatch.setattr(launcher.canonical,'preflight',lambda x:None)
    monkeypatch.setattr(launcher.canonical,'frozen_pin_checks',lambda:{'scenario':True})
    import torch
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:0)
    with pytest.raises(RuntimeError,match='requires TWO CUDA GPUs'):
        launcher.disk_preflight(args)
    assert not list(tmp_path.iterdir())
