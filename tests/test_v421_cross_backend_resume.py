"""Worker topology cannot change case identity or invalidate an identical best."""
import hashlib
import json
from types import SimpleNamespace


def test_independent_completed_evaluation_can_resume_on_pool_backend(tmp_path,monkeypatch):
    import torch
    from tests.test_v419_wandb_three_sections import _fixture_run,_case
    from scripts import v419_deferred_val100_test1000 as workflow
    from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL,case_seeds,independent_metadata
    from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
    root=_fixture_run(tmp_path);out=root/'deferred_val100_test1000'
    for name in ('validation_snapshots.jsonl','validation_top20_candidates.jsonl',
                 'best_validation.json','heldout_test.json','complete.json'):(out/name).unlink()
    monkeypatch.setattr(workflow,'_source_check',lambda bank:None)
    calls=[]
    def evaluate(**kwargs):
        calls.append(kwargs['eval_episodes'])
        n=kwargs['eval_episodes'];base=kwargs['base_seed'];snap=kwargs['snapshot']
        seeds=case_seeds(base,n);hashes=[hashlib.sha256(str(s).encode()).hexdigest() for s in seeds]
        rows=[{**_case(i,tp=3 if snap['vector_step']==150 else 1),
               'eval_seed':s,'map_sha256':h} for i,(s,h) in enumerate(zip(seeds,hashes))]
        return dict(vector_step=snap['vector_step'],actor_sha256=snap['sha256'],
            eval_seed_base=base,requested_episodes=n,eval_batch_envs=kwargs['batch_envs'],
            deterministic=True,paired_seed_bank=True,metrics=summarize_episode_rows(rows),
            evaluation_source_digest=workflow.evaluation_source_digest(),
            **independent_metadata(base,n,hashes))
    monkeypatch.setattr(workflow,'_eval_snapshot',evaluate)
    args=SimpleNamespace(bank_dir=root/'actor_bank',output_dir=out,device='cpu',
        eval_backend='sequential',seed_protocol=PROTOCOL,eval_batch_envs=100,
        validation_episodes=100,test_episodes=1000,dry_run=False,
        allow_small_cpu_protocol=False,wandb_online=False)
    workflow.execute(args)
    before=(out/'heldout_test.json').read_bytes()
    monkeypatch.setattr(torch.cuda,'device_count',lambda:2)
    def no_pending(**kwargs):
        assert not kwargs['jobs'],'all checkpoints already have identical independent Val100 records'
        return {}
    monkeypatch.setattr(workflow,'evaluate_validation_pool',no_pending)
    args.device='cuda:0';args.eval_backend='pool4000';args.gpu_devices='1'
    assert workflow.execute(args)['status']=='COMPLETE'
    assert calls==[100,100,1000]
    assert (out/'heldout_test.json').read_bytes()==before
