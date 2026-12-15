"""V419 independent bounded Top20 selection from six training metrics."""
from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass

import pytest
import torch

from baselines_clean.v419_actor_bank import V419ActorBank,sha256_file
from baselines_clean.v419_top20_training import (
    V419TrainingTop20,rank_training,read_top20,CAPACITY,METRIC_KEYS,
)


@dataclass
class _Cfg:
    tau:float=.01


class _Agent:
    obs_dim=91
    cont_dim=5
    disc_dim=8
    cfg=_Cfg()
    def __init__(self):self.actor=torch.nn.Linear(2,1)


def _bank(root,min_episodes=1,restored=None,start_step=0):
    path=root/'actor_bank'
    agentbank=V419ActorBank(path,algo='matd3',seed=44,train_envs=1024,
                           stride=150,horizon=1000,obs_dim=91,cont_dim=5,disc_dim=8,
                           tau=.01,xy_geometry='radial_disk',share_param=True,
                           source_digest='fake123',resume_step=start_step if restored else None)
    if restored is None:
        agentbank.capture(_Agent(),step=0,updates=0,completed_episodes=0)
    t=V419TrainingTop20(root/'top20_bank',actor_bank=agentbank,
                         min_episodes=min_episodes,restored_state=restored,
                         start_step=start_step)
    return agentbank,t


def _win(step,targets,safety=1.0,uncertainty=330.0,pdr=60.0,delay=55.0,
         reward=100.0,episodes=10):
    return dict(train_outer_step_end=step,completed_episodes=episodes,
                cumulative_completed_episodes=episodes*step,
                mean_episode_return=reward,
                mean_gcs_true_targets=targets,
                mean_gcs_uncertainty_sum=uncertainty,
                mean_safety_uav_step_events=safety,
                mean_gcs_matured_pdr_pct=pdr,
                mean_gcs_e2e_delay_ms=delay)


def test_six_metrics_rank_and_null_pdr_delay_handling():
    w=_win(25,4)
    assert rank_training(_win(50,5),50)>rank_training(w,25)
    assert rank_training(_win(50,4,safety=.2),50)>rank_training(w,25)
    assert rank_training(_win(50,4,uncertainty=200),50)>rank_training(w,25)
    assert rank_training(_win(50,4,pdr=80),50)>rank_training(w,25)
    assert rank_training(_win(50,4,delay=20),50)>rank_training(w,25)
    assert rank_training(_win(50,4,reward=200),50)>rank_training(w,25)
    assert rank_training(w,25)>rank_training(_win(50,4,pdr=None),50)
    assert rank_training(w,25)>rank_training(_win(50,4,delay=None),50)
    with pytest.raises(ValueError):rank_training(_win(25,4,pdr=120),25)
    with pytest.raises(ValueError):rank_training(_win(25,4,reward=float('nan')),25)


def test_only_20_winners_saved_eviction_min_samples_digest(tmp_path):
    a=_Agent()
    _,bank=_bank(tmp_path,min_episodes=8)
    assert not bank.consider(a,step=10,updates=1,window=_win(10,1,episodes=3))
    assert not list((tmp_path/'top20_bank').glob('top20_step*.pt'))
    for i in range(1,26):
        s=i*25
        with torch.no_grad():a.actor.weight.add_(.0001)
        accepted=bank.consider(a,step=s,updates=i*4,
                               window=_win(s,float(i)/2,episodes=10))
        assert accepted
        assert len(bank.manifest['candidates'])<=20
    bank.finalize(625)
    recorded=read_top20(bank.root)
    assert len(recorded['candidates'])==CAPACITY
    assert len(list(bank.root.glob('top20_step*.pt')))==20
    steps={r['vector_step'] for r in recorded['candidates']}
    assert steps=={i*25 for i in range(6,26)}
    assert recorded['visibility']=='selection_only_no_wandb_plots'
    assert all(set(METRIC_KEYS).issubset(r['window_metrics']) for r in recorded['candidates'])
    corrupt=bank.root/recorded['candidates'][0]['file']
    corrupt.write_bytes(b'bad actor')
    with pytest.raises(ValueError,match='damaged'):
        read_top20(bank.root)


def test_exact_top20_checkpoint_restore_resurrects_evicted_winners(tmp_path):
    a=_Agent()
    _,bank=_bank(tmp_path)
    for i in range(1,6):
        s=i*25
        bank.consider(a,step=s,updates=i,window=_win(s,float(i)))
    checkpoint=bank.state_dict()
    checkpoint_files={k:sha256_file(bank.root/k) for k in checkpoint['files']}
    # Progress after the full-state checkpoint: the Top20 winners change.
    for i in range(6,28):
        s=i*25
        bank.consider(a,step=s,updates=i,window=_win(s,float(i%20)/2))
    assert any(not (bank.root/f).exists() for f in checkpoint_files)
    # Actual full-session load provides saved Top20 bytes and saved step.
    _,restored=_bank(tmp_path,min_episodes=1,restored=checkpoint,start_step=125)
    r=read_top20(restored.root,require_complete=False)
    assert [e['vector_step'] for e in r['candidates']]==[125,100,75,50,25]
    assert {k:sha256_file(restored.root/k) for k in checkpoint_files}==checkpoint_files
    assert list(restored.root.glob('orphaned_after_resume_at_00000125_*'))
    restored.consider(a,step=150,updates=6,window=_win(150,6))
    assert len(read_top20(restored.root,require_complete=False)['candidates'])==6
    bad={**checkpoint,'files':dict(checkpoint['files'])}
    key=next(iter(bad['files']))
    bad['files'][key]=b'invalid content'
    with pytest.raises(ValueError,match='Corrupted'):
        _bank(tmp_path,min_episodes=1,restored=bad,start_step=125)


def test_top20_must_be_incomplete_on_resume_and_no_duplicate_logs(tmp_path):
    a=_Agent()
    _,bank=_bank(tmp_path)
    bank.consider(a,step=25,updates=4,window=_win(25,1))
    with pytest.raises(ValueError,match='Nonmonotone'):
        bank.consider(a,step=25,updates=4,window=_win(25,1))
    cp=bank.state_dict()
    bank.finalize(25)
    with pytest.raises(ValueError,match='finalized'):
        _bank(tmp_path,restored=cp,start_step=25)


def test_top20_can_win_final_selection_without_appearing_on_wandb_plots(tmp_path,monkeypatch):
    """Selection pool includes Top20, but only Actor150 goes to plot feed."""
    from argparse import Namespace
    from scripts import v419_deferred_val100_test1000 as workflow
    from scripts.v419_wandb_actor150_plots_only import plot_rows
    from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows

    agent=_Agent()
    actorbank,topbank=_bank(tmp_path)
    actorbank.capture(agent,step=3,updates=4,completed_episodes=2,final=True)
    topbank.consider(agent,step=2,updates=4,window=_win(2,2))
    topbank.finalize(3)

    invoked=[]
    def eval_stub(*,bank,snapshot,bank_dir,device,eval_episodes,batch_envs,base_seed):
        top=Path(bank_dir).name=='top20_bank'
        invoked.append((base_seed,snapshot['vector_step'],top))
        records=[]
        for j in range(eval_episodes):
            records.append(dict(eval_case_id=j,world_id=j,episode_return=10.0,
                episode_length=3,gcs_true_targets=6.0 if top else 1.0,
                gcs_false_positive_cells=0.0,gcs_uncertainty_sum=320.0,
                safety_uav_step_events=0.0,gcs_data_offered=4,
                gcs_data_received=4,gcs_data_unique_arrivals=4,
                gcs_data_delay_sum_us=12000,gcs_pending_cohorts=0,
                gcs_cohort_valid=True,gcs_cohort_matured=True))
        return dict(vector_step=snapshot['vector_step'],
            actor_sha256=snapshot['sha256'],eval_seed_base=base_seed,
            requested_episodes=eval_episodes,paired_seed_bank=True,
            deterministic=True,metrics=summarize_episode_rows(records))

    monkeypatch.setattr(workflow,'_eval_snapshot',eval_stub)
    args=Namespace(bank_dir=actorbank.root,output_dir=tmp_path/'eval',
                   device='cpu',eval_batch_envs=2,validation_episodes=2,
                   test_episodes=3,dry_run=False,allow_small_cpu_protocol=True)
    result=workflow.execute(args)
    assert result['status']=='COMPLETE'
    assert result['selected_actor_step']==2
    assert result['selected_actor_origin']=='top20_selection_only'
    assert result['validation_snapshots']==2
    assert result['extra_top20_validated_candidates']==1
    assert [a[1] for a in invoked]==[0,3,2,2]
    assert invoked[-1][0]==workflow.TEST_SEED and invoked[-1][2] is True
    plot_file=tmp_path/'eval/validation_snapshots.jsonl'
    top_file=tmp_path/'eval/validation_top20_candidates.jsonl'
    assert [json.loads(r)['vector_step'] for r in plot_file.read_text().splitlines()]==[0,3]
    assert [json.loads(r)['vector_step'] for r in top_file.read_text().splitlines()]==[2]
    # Plot export MUST ignore top20 file even when it won best checkpoint.
    plot_points=plot_rows(actorbank.root,tmp_path/'eval',episodes=2)
    assert [p['train/vector_step'] for p in plot_points]==[0,3]
    assert all('top20' not in k for p in plot_points for k in p)
    # Rerun is idempotent: it reuses the held-out result instead of testing twice.
    old_calls=len(invoked)
    assert workflow.execute(args)['selected_actor_step']==2
    assert len(invoked)==old_calls


def test_plot_only_uploader_sends_numerical_actor150_scalars_no_artifacts(monkeypatch,tmp_path):
    import sys
    import types
    from scripts import v419_wandb_actor150_plots_only as uploader

    records=[]
    init_args=[]
    class FakeRun:
        def log(self,data,*,step):
            records.append((data,step))
        def finish(self):
            records.append(('finished',None))
    class FakeSettings:
        def __init__(self,**kwargs):
            self.kwargs=kwargs
    def fake_init(**kwargs):
        init_args.append(kwargs)
        return FakeRun()
    fake=types.SimpleNamespace(init=fake_init,Settings=FakeSettings)
    monkeypatch.setitem(sys.modules,'wandb',fake)
    monkeypatch.setattr(uploader,'plot_rows',lambda bank_dir,eval_dir:[
        {'train/vector_step':0,'val150/gcs_true_targets':1.0},
        {'train/vector_step':150,'val150/gcs_true_targets':3.0,
         'val150/gcs_matured_pdr_pct':95.5},
    ])
    uploader.main(['--bank-dir',str(tmp_path/'actor_bank'),
                   '--eval-dir',str(tmp_path/'deferred_val100_test1000'),
                   '--project','testproject'])
    assert len(records)==3 and records[-1]==('finished',None)
    assert [r[1] for r in records[:2]]==[0,150]
    assert all(set(payload).issubset(set(uploader.METRICS.values())|{'train/vector_step'})
               for payload,_ in records[:2])
    assert all(not isinstance(x,str) for payload,_ in records[:2] for x in payload.values())
    assert len(init_args)==1 and init_args[0]['save_code'] is False
    opts=init_args[0]['settings'].kwargs
    assert opts['console']=='off'
    assert opts['disable_code'] is True and opts['disable_git'] is True
    assert opts['disable_job_creation'] is True and opts['x_disable_stats'] is True
