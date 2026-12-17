"""Protocol boundaries and fail-closed worker results, without renting GPUs."""
import importlib
from types import SimpleNamespace
import pytest


def backend():return importlib.import_module('scripts.eval_pool4000.coordinator')


def test_cuda_defaults_to_4000_pool_and_test1000_is_one_batch():
    m=backend()
    args=SimpleNamespace(eval_backend='auto',device='cuda:0',test_episodes=1000,eval_batch_envs=100)
    assert m.pool_enabled(args)
    assert m.test_batch_envs(args)==1000
    args.device='cpu'
    assert not m.pool_enabled(args)
    assert m.test_batch_envs(args)==100
    args.eval_backend='pool4000'
    with pytest.raises(ValueError,match='CUDA'):m.pool_enabled(args)


def test_sequential_backend_keeps_previous_batch_protocol():
    args=SimpleNamespace(eval_backend='sequential',device='cuda:0',test_episodes=1000,eval_batch_envs=100)
    assert not backend().pool_enabled(args)
    assert backend().test_batch_envs(args)==100


def test_worker_request_fingerprint_detects_seed_checkpoint_and_topology_drift():
    from scripts.eval_pool4000.worker import request_digest
    request=dict(seed=1000000044,device='cuda:0',jobs=[dict(sha256='a'*64)])
    baseline=request_digest(request)
    assert request_digest(dict(reversed(list(request.items()))))==baseline
    for key,value in [('seed',1000000045),('device','cuda:1'),('jobs',[])]:
        assert request_digest({**request,key:value})!=baseline


def test_workers_start_concurrently_and_failed_wave_cancels_sibling(tmp_path):
    # Real subprocess barrier: serial launch-and-wait deadlocks this fixture.
    import sys
    m=backend()
    gate=tmp_path/'ready'
    code="import pathlib,time,sys;p=pathlib.Path(sys.argv[1]);p.write_text('yes');end=time.monotonic()+5\nwhile not pathlib.Path(sys.argv[2]).exists():\n if time.monotonic()>end:sys.exit(5)\n time.sleep(.01)"
    a,b=tmp_path/'a',tmp_path/'b'
    jobs=[([sys.executable,'-c',code,str(a),str(b)],tmp_path/'a.log'),
          ([sys.executable,'-c',code,str(b),str(a)],tmp_path/'b.log')]
    m.run_concurrent(jobs)
    assert a.read_text()==b.read_text()=='yes'
    with pytest.raises(RuntimeError,match='worker'):
        m.run_concurrent([([sys.executable,'-c','raise SystemExit(7)'],tmp_path/'fail.log'),
            ([sys.executable,'-c','import time;time.sleep(30)'],tmp_path/'slow.log')])


def test_worker_module_imports_when_parent_started_outside_repository(tmp_path,monkeypatch):
    import sys
    monkeypatch.chdir(tmp_path)
    log=tmp_path/'worker.log'
    backend().run_concurrent([([sys.executable,'-m','scripts.eval_pool4000.worker','--help'],log)])
    assert '--request' in log.read_text()


def test_sequential_legacy_best_metadata_remains_resumable(tmp_path,monkeypatch):
    # The existing completed-run fixture carries pre-pool best_validation.json.
    import json
    from tests.test_v419_wandb_three_sections import _fixture_run,_case
    from scripts import v419_deferred_val100_test1000 as workflow
    from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
    from baselines_clean.evaluation_seed_bank_v420 import expected_chunks
    root=_fixture_run(tmp_path)
    monkeypatch.setattr(workflow,'_source_check',lambda bank:None)
    out=root/'deferred_val100_test1000'
    for name in ('validation_snapshots.jsonl','validation_top20_candidates.jsonl',
                 'best_validation.json','heldout_test.json','complete.json'):
        (out/name).unlink()
    def evaluate(**kwargs):
        s=kwargs['snapshot'];n=kwargs['eval_episodes'];seed=kwargs['base_seed']
        return dict(vector_step=s['vector_step'],actor_sha256=s['sha256'],
            eval_seed_base=seed,requested_episodes=n,eval_batch_envs=100,
            chunks=expected_chunks(seed,n,100),deterministic=True,paired_seed_bank=True,
            evaluation_source_digest=workflow.evaluation_source_digest(),
            metrics=summarize_episode_rows([_case(i,tp=3 if s['vector_step']==150 else 1) for i in range(n)]))
    monkeypatch.setattr(workflow,'_eval_snapshot',evaluate)
    args=SimpleNamespace(bank_dir=root/'actor_bank',output_dir=root/'deferred_val100_test1000',
        device='cpu',eval_backend='sequential',eval_batch_envs=100,validation_episodes=100,
        test_episodes=1000,dry_run=False,allow_small_cpu_protocol=False,wandb_online=False)
    assert workflow.execute(args)['status']=='COMPLETE'
    path=out/'best_validation.json'
    legacy=json.loads(path.read_text());legacy.pop('test_batch_envs',None)
    path.write_text(json.dumps(legacy))
    assert workflow.execute(args)['status']=='COMPLETE'


def test_evaluator_digest_changes_when_pool_implementation_changes(tmp_path):
    m=backend()
    folder=tmp_path/'scripts/eval_pool4000'
    folder.mkdir(parents=True)
    code=folder/'worker.py'
    code.write_text('version=1\n')
    entry=tmp_path/'scripts/v419_deferred_val100_test1000.py'
    entry.write_text('entry=1\n')
    before=m.evaluation_source_digest(tmp_path)
    code.write_text('version=2\n')
    assert m.evaluation_source_digest(tmp_path)!=before


def test_pooled_workflow_tests_selected_checkpoint_in_one_1000_world_batch(tmp_path,monkeypatch):
    import json
    import torch
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    from tests.test_v419_wandb_three_sections import _fixture_run,_case
    from scripts import v419_deferred_val100_test1000 as workflow
    from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
    from baselines_clean.evaluation_seed_bank_v420 import expected_chunks
    root=_fixture_run(tmp_path);out=root/'deferred_val100_test1000'
    for name in ('validation_snapshots.jsonl','validation_top20_candidates.jsonl',
                 'best_validation.json','heldout_test.json','complete.json'):(out/name).unlink()
    monkeypatch.setattr(workflow,'_source_check',lambda bank:None)
    def record(snap,n,seed,batch):
        return dict(vector_step=snap['vector_step'],actor_sha256=snap['sha256'],
            eval_seed_base=seed,requested_episodes=n,eval_batch_envs=batch,
            chunks=expected_chunks(seed,n,batch),deterministic=True,paired_seed_bank=True,
            metrics=summarize_episode_rows([_case(i,tp=3 if snap['vector_step']==150 else 1) for i in range(n)]))
    def pool(**kwargs):
        assert [j['snapshot']['vector_step'] for j in kwargs['jobs']]==[0,150]
        return {j['snapshot']['sha256']:record(j['snapshot'],100,workflow.VAL_SEED,100)
                for j in kwargs['jobs']}
    def heldout(**kwargs):
        assert kwargs['snapshot']['vector_step']==150
        assert kwargs['eval_episodes']==kwargs['batch_envs']==1000
        assert kwargs['base_seed']==workflow.TEST_SEED
        assert kwargs['device']=='cuda:1'
        return record(kwargs['snapshot'],1000,kwargs['base_seed'],1000)
    monkeypatch.setattr(workflow,'evaluate_validation_pool',pool)
    monkeypatch.setattr(workflow,'_eval_snapshot',heldout)
    args=SimpleNamespace(bank_dir=root/'actor_bank',output_dir=out,device='cuda:0',
        eval_backend='pool4000',gpu_devices='1',eval_batch_envs=100,validation_episodes=100,
        test_episodes=1000,dry_run=False,allow_small_cpu_protocol=False,wandb_online=False)
    assert workflow.execute(args)['selected_actor_step']==150
    saved=json.loads((out/'heldout_test.json').read_text())
    assert saved['chunks']==[dict(seed=2000000044,worlds=1000)]


def test_concurrent_warp_workers_use_separate_compiler_caches(tmp_path):
    import sys
    logs=[tmp_path/'gpu0.log',tmp_path/'gpu1.log']
    code='import warp as wp;wp.init();print(wp.config.kernel_cache_dir)'
    backend().run_concurrent([([sys.executable,'-c',code],p) for p in logs])
    caches=[p.read_text().strip().splitlines()[-1] for p in logs]
    assert caches[0]!=caches[1]
    assert all(str(tmp_path) in c for c in caches)
