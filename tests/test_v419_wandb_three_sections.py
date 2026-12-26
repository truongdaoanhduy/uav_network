"""Strict plot-only three W&B sections with Actor150/Top20 isolation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from baselines_clean.v419_actor_bank import V419ActorBank,_atomic_json
from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
from baselines_clean.v419_wandb_three_sections import (
    ThreeSectionWandb,training_point,evaluation_points,build_test_payload,
)
from scripts.v419_wandb_three_sections import local_phase_data,sync


@dataclass
class _Cfg:
    tau:float=.01

class _Actor:
    obs_dim=91
    cont_dim=5
    disc_dim=8
    cfg=_Cfg()
    def __init__(self):self.actor=torch.nn.Linear(2,1)

class _Wandb:
    def __init__(self):
        self.init_calls=[]
        self.runs=[]
        self.histograms=[]
    class Settings:
        def __init__(self,**kwargs):self.options=kwargs
    class Histogram:
        def __init__(self,*,np_histogram):
            self.counts,self.edges=np_histogram
    class Table:
        def __init__(self,*,data,columns):
            self.data=data;self.columns=columns
    class plot:
        @staticmethod
        def line(table,x,y,title=''):
            return ('line',table,x,y,title)
    class _Run:
        def __init__(self):
            self.rows=[];self.metrics=[];self.closed=False;self.summary={}
        def define_metric(self,*args,**kwargs):self.metrics.append((args,kwargs))
        def log(self,x):self.rows.append(x)
        def finish(self):self.closed=True
    def init(self,**kwargs):
        self.init_calls.append(kwargs)
        run=self._Run()
        self.runs.append(run)
        return run


def _case(world,*,tp=2):
    return dict(eval_case_id=world,world_id=world,episode_return=10.0+world%4,
        episode_length=3,gcs_true_targets=float(tp),gcs_false_positive_cells=0.,
        gcs_uncertainty_sum=350.,safety_uav_step_events=1.,
        gcs_data_offered=10,gcs_data_received=8,
        gcs_data_unique_arrivals=9,gcs_data_delay_sum_us=27000,
        gcs_pending_cohorts=0,gcs_cohort_valid=True,gcs_cohort_matured=True,
        gcs_matured_pdr_pct=80.,gcs_e2e_delay_ms=3.)


def _fixture_run(root):
    actor=_Actor()
    bank=V419ActorBank(root/'actor_bank',algo='matd3',seed=44,train_envs=1024,
        stride=150,horizon=1000,obs_dim=91,cont_dim=5,disc_dim=8,
        tau=.01,xy_geometry='box',share_param=True,source_digest='fixture')
    bank.capture(actor,step=0,updates=0,completed_episodes=0)
    bank.capture(actor,step=150,updates=600,completed_episodes=100,final=True)
    b=bank.manifest
    ed=root/'deferred_val100_test1000';ed.mkdir()
    windows=[dict(train_outer_step_start=1,train_outer_step_end=25,
          mean_episode_return=15.0,mean_gcs_true_targets=1.,
          mean_gcs_uncertainty_sum=385.0,mean_safety_uav_step_events=3.,
          mean_gcs_matured_pdr_pct=None,mean_gcs_e2e_delay_ms=None,
          completed_episodes=10,cumulative_completed_episodes=10),
          dict(train_outer_step_start=26,train_outer_step_end=50,
          mean_episode_return=22.0,mean_gcs_true_targets=4.,
          mean_gcs_uncertainty_sum=320.0,mean_safety_uav_step_events=2.,
          mean_gcs_matured_pdr_pct=86.,mean_gcs_e2e_delay_ms=7.,
          completed_episodes=12,cumulative_completed_episodes=22)]
    (root/'fig10_training_windows.jsonl').write_text(''.join(json.dumps(w)+'\n' for w in windows))
    val=[]
    for snap in b['snapshots']:
        step=snap['vector_step'];rows=[_case(j,tp=3 if step==150 else 1) for j in range(100)]
        val.append(dict(vector_step=step,actor_sha256=snap['sha256'],
            eval_seed_base=1000000044,requested_episodes=100,
            deterministic=True,paired_seed_bank=True,
            metrics=summarize_episode_rows(rows)))
    (ed/'validation_snapshots.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in val))
    # Poison the Top20 selection journal: reading this would be a regression.
    (ed/'validation_top20_candidates.jsonl').write_text('INVALID AND NOT FOR WANDB\n')
    test=dict(vector_step=150,actor_sha256=b['snapshots'][-1]['sha256'],
        eval_seed_base=2000000044,requested_episodes=1000,
        deterministic=True,paired_seed_bank=True,
        metrics=summarize_episode_rows([_case(j,tp=4) for j in range(1000)]))
    _atomic_json(ed/'heldout_test.json',test)
    _atomic_json(ed/'best_validation.json',dict(best_actor_step=150,
                best_actor_sha256=b['snapshots'][-1]['sha256']))
    _atomic_json(ed/'complete.json',dict(status='COMPLETE',heldout_episodes=1000,
              selected_actor_step=150,
              selected_actor_sha256=b['snapshots'][-1]['sha256'],
              test_selection_leakage=False))
    return root


def test_3_sections_one_run_and_only_plot_values(tmp_path):
    root=_fixture_run(tmp_path)
    f=_Wandb()
    result=sync(run_dir=root,project='uav-v419',algo='matd3',wandb_module=f)
    assert result['status']=='SYNC_DONE'
    assert (result['uploaded_training_points'],result['uploaded_evaluation_points'],
            result['uploaded_test_best'])==(2,2,True)
    assert result['top20_convergence_points']==0
    assert len(f.runs)==1
    run=f.runs[0]
    assert run.closed
    assert [name[0][0] for name in run.metrics if name[0][0].endswith('*')]==['Training/*','Evaluation/*','Test/cdf_*']
    assert all(kwargs.get('hidden') for args,kwargs in run.metrics if args[0] in ('training_episodes','env_step','test_percentile','Training/vector_step','Evaluation/vector_step','Test/best_actor_step'))
    non_cdf=[r for r in run.rows if 'test_percentile' not in r]
    cdf_rows=[r for r in run.rows if 'test_percentile' in r]
    assert len(non_cdf)==5 and len(cdf_rows)==101
    sections=[{k.split('/')[0] for k in x if k not in ('env_step','training_episodes')} for x in non_cdf]
    assert sections==[{'Training'},{'Training'},{'Evaluation'},{'Evaluation'},{'Test'}]
    assert [x['Evaluation/vector_step'] for x in non_cdf[2:4]]==[0,150]
    assert all(all(not isinstance(v,(list,dict)) for v in x.values()) for x in run.rows)
    assert all('top20' not in k.lower() for x in run.rows for k in x)
    test=non_cdf[-1]
    assert test['Test/best_actor_step']==150
    assert test['Test/gcs_confirmed_targets']==4
    assert not any(k.endswith('_distribution') for k in test)
    assert 'Test/cdf_pdr_pct' in cdf_rows[50] and 'Test/cdf_e2e_delay_ms' in cdf_rows[50]
    assert f.init_calls[0]['settings'].options['console']=='off'
    assert f.init_calls[0]['settings'].options['x_disable_stats'] is True
    assert f.init_calls[0]['settings'].options['x_disable_machine_info'] is True
    assert f.init_calls[0]['settings'].options['x_disable_meta'] is True
    assert f.init_calls[0]['settings'].options['x_save_requirements'] is False
    assert f.init_calls[0]['settings'].options['disable_git'] is True
    assert f.init_calls[0]['save_code'] is False
    # Identical W&B run ID is resumed: no duplicate history entries.
    g=_Wandb()
    again=sync(run_dir=root,project='uav-v419',algo='matd3',wandb_module=g)
    assert again['uploaded_training_points']==0
    assert again['uploaded_evaluation_points']==0
    assert again['uploaded_test_best'] is False
    assert not g.runs[0].rows
    assert g.init_calls[0]['id']==f.init_calls[0]['id']


def test_training_scalar_none_skipped_diagnostics_and_rollback_forks(tmp_path):
    window={'train_outer_step_end':25,'mean_episode_return':0.,
        'mean_gcs_true_targets':1.,'mean_gcs_uncertainty_sum':395.,
        'mean_safety_uav_step_events':5.,'mean_gcs_matured_pdr_pct':None,
        'mean_gcs_e2e_delay_ms':None,'completed_episodes':0,
        'cumulative_completed_episodes':100}
    p=training_point(window,step=25,critic_loss=1.2,actor_loss=-1.,
                     extra={'q1_mean':0.2,'entropy_c':1.7})
    assert p['Training/critic_loss']==pytest.approx(1.2)
    assert p['Training/q1_mean']==pytest.approx(.2)
    assert p['Training/entropy_c']==pytest.approx(1.7)
    assert 'Training/gcs_matured_pdr_pct' not in p
    assert 'Training/gcs_e2e_delay_ms' not in p
    assert 'Training/completed_episodes_window' in p
    with pytest.raises(ValueError):training_point(window,step=26)
    with pytest.raises(ValueError):training_point(window,step=25,extra={'unused':3.})
    f=_Wandb()
    repo=ThreeSectionWandb(tmp_path,project='uav-v419',entity=None,
            algo='matd3',seed=44,wandb_module=f)
    assert repo.emit_training(p)
    assert not repo.emit_training(p)
    old_id=repo.data['run_id']
    repo.close()
    g=_Wandb()
    branch=ThreeSectionWandb(tmp_path,project='uav-v419',entity=None,
            algo='matd3',seed=44,training_resume_step=0,wandb_module=g)
    assert branch.data['run_id']!=old_id
    assert branch.data['last_training_step']==-1
    assert branch.data['previous_runs'][-1]['run_id']==old_id
    branch.close()


def test_fail_closed_wrong_test_actor_and_incomplete_run(tmp_path):
    r=_fixture_run(tmp_path)
    test=json.loads((r/'deferred_val100_test1000/heldout_test.json').read_text())
    b=json.loads((r/'deferred_val100_test1000/best_validation.json').read_text())
    f=_Wandb()
    with pytest.raises(ValueError,match='Actor'):
        build_test_payload(test,{**b,'best_actor_sha256':'bad'},wandb_module=f)
    with pytest.raises(ValueError,match='Test1000'):
        build_test_payload({**test,'requested_episodes':3},b,wandb_module=f)
    # Every W&B section is populated from its source, no leaking Top20 file.
    data=local_phase_data(r)
    assert len(data['training'])==2 and len(data['evaluation'])==2
    assert data['test']['metrics']['completed_episodes']==1000
    # Training can be streamed before any validation/test files exist.
    (r/'deferred_val100_test1000/complete.json').unlink()
    dry=sync(run_dir=r,project='uav-v419',dry_run=True)
    assert dry['test_best_only_available'] is False
    assert not (r/'wandb_three_sections_run.json').exists()


def test_eval_streams_actor150_before_best_only_test_same_run_id(tmp_path,monkeypatch):
    """Deferred evaluator streams Val100 points live; one Test1000 point later."""
    import sys
    from argparse import Namespace
    from scripts import v419_deferred_val100_test1000 as workflow
    root=_fixture_run(tmp_path)
    ed=root/'deferred_val100_test1000'
    for name in ('validation_snapshots.jsonl','validation_top20_candidates.jsonl',
                 'best_validation.json','heldout_test.json','complete.json'):
        (ed/name).unlink()
    monkeypatch.setattr(workflow,'_source_check',lambda bank:None)
    events=[]
    def eval_stub(*,bank,snapshot,bank_dir,device,eval_episodes,batch_envs,base_seed,seed_protocol=None):
        events.append((snapshot['vector_step'],eval_episodes,base_seed))
        rows=[_case(i,tp=4 if snapshot['vector_step']==150 else 1)
              for i in range(eval_episodes)]
        return dict(vector_step=snapshot['vector_step'],
                    actor_sha256=snapshot['sha256'],
                    eval_seed_base=base_seed,requested_episodes=eval_episodes,
                    eval_batch_envs=batch_envs,chunks=__import__('baselines_clean.evaluation_seed_bank_v420',
                        fromlist=['expected_chunks']).expected_chunks(base_seed,eval_episodes,batch_envs),
                    deterministic=True,paired_seed_bank=True,
                    metrics=summarize_episode_rows(rows))
    monkeypatch.setattr(workflow,'_eval_snapshot',eval_stub)
    fake=_Wandb()
    monkeypatch.setitem(sys.modules,'wandb',fake)
    args=Namespace(bank_dir=root/'actor_bank',output_dir=ed,device='cpu',
        eval_batch_envs=100,validation_episodes=100,test_episodes=1000,
        dry_run=False,allow_small_cpu_protocol=False,
        wandb_online=True,wandb_project='uav-v419',wandb_entity=None,
        wandb_mode='online')
    summary=workflow.execute(args)
    assert summary['selected_actor_step']==150
    assert events==[(0,100,1000000044),(150,100,1000000044),
                    (150,1000,2000000044)]
    assert len(fake.runs)==1
    non_cdf=[{k.split('/')[0] for k in p if k not in ('env_step','training_episodes')} for p in fake.runs[0].rows if 'test_percentile' not in p]
    cdf_rows=[p for p in fake.runs[0].rows if 'test_percentile' in p]
    assert non_cdf==[{'Evaluation'},{'Evaluation'},{'Training'},{'Training'},{'Test'}]
    assert len(cdf_rows)==101
    assert not any('top20' in k.lower() for run in fake.runs
                   for p in run.rows for k in p)
    assert all(run.closed for run in fake.runs)


def test_emit_training_updates_live_completed_episodes_summary_without_extra_chart(tmp_path):
    from baselines_clean.v419_wandb_three_sections import ThreeSectionWandb, training_point
    fake = _Wandb()
    wb = ThreeSectionWandb(tmp_path, project='uav-v419', entity=None,
                           algo='matd3', seed=44, wandb_module=fake)
    run = fake.runs[0]
    run.summary = {}
    class _Cfg(dict):
        def update(self, d, **kw): super().update(d)
    run.config = _Cfg()
    win = {'train_outer_step_end': 200, 'cumulative_completed_episodes': 256,
           'completed_episodes': 256,
           'mean_episode_return': 120.0, 'mean_gcs_true_targets': 5.0,
           'full_target_success_rate': 0.1, 'mean_gcs_uncertainty_sum': 210.0,
           'mean_safety_uav_step_events': 40.0, 'mean_gcs_false_positive_cells': 1.0,
           'gcs_matured_pdr_pct': 92.0, 'gcs_e2e_delay_ms': 12.0,
           'mean_hop_count': 1.2}
    pt = training_point(win, step=200, critic_loss=0.5, actor_loss=-0.1)
    assert wb.emit_training(pt) is True
    assert run.config['completed_episodes'] == 256 and 'completed_episodes' not in run.summary
    assert wb.data['completed_episodes'] == 256
    assert 'Training/completed_episodes_total' not in run.rows[-1]
    assert 'completed_episodes' not in run.rows[-1]
    win2 = dict(win, train_outer_step_end=400, cumulative_completed_episodes=512)
    assert wb.emit_training(training_point(win2, step=400, critic_loss=0.4, actor_loss=-0.2)) is True
    assert run.config['completed_episodes'] == 512 and 'completed_episodes' not in run.summary
    assert wb.data['completed_episodes'] == 512
    wb.close()
