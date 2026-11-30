"""Three-stage W&B: prioritized real metrics and no loss of diagnostic history."""
from __future__ import annotations
from types import SimpleNamespace
import pytest
import wandb_workspaces.reports.v2 as wr
from scripts.maintenance import v188_wandb_core_detail_dashboard as dashboard


def metric(ref):return getattr(ref,'name',ref)


def fixture(available_val=(),available_test=()):
    train=list(dashboard.TRAIN_CORE)+[
        'optimizer/critic_loss','optimizer/actor_loss',
        'reward_trace/reward_mean','safety/shield_intervention_mean',
        'train/ds_gcs_ignorance_legal_mean','resources/gpu_0/utilization_pct',
    ]
    model=['model/actor_parameters_total','model/num_uavs']
    val=[f'validation/{m}/{stat}' for m in dashboard.MEASURES
         for stat in dashboard.STATS]+['validation/evaluation_episodes']
    test=[f'test/{m}/{stat}' for m in dashboard.MEASURES
          for stat in dashboard.STATS]+['test/evaluation_episodes']
    run=SimpleNamespace(id=dashboard.RUN_ID,
                        name='V157-MATD3-EP20000-STEP1000-S44',
                        state='running',url='https://wandb.ai/runs/example')
    view,manifest=dashboard.build(
        run,set(train+model),train,model,val,test,
        list(available_val),list(available_test),
        {'train':2,'reward':260,'optimizer':900,'resources':1200})
    return view,manifest,train,model,val,test


def test_six_main_train_episodes_followed_by_complete_details():
    view,manifest,train,model,val,test=fixture()
    assert len(view.sections)==3
    assert len(view.sections[0].panels)==len(train)+len(model)+1
    panels=view.sections[0].panels
    assert [metric(p.y[0]) for p in panels[:6]]==list(dashboard.TRAIN_CORE)
    assert all(metric(p.x)=='time/train_episodes' for p in panels[:6])
    assert all(p.smoothing_type=='none' for p in panels[:6])
    assert isinstance(panels[6],wr.MarkdownPanel)
    assert 'CHI TIẾT' in panels[6].markdown
    after=panels[7:]
    shown={metric(p.y[0]) if isinstance(p,wr.LinePlot) else metric(p.metric)
           for p in after}
    assert shown==set(train+model)-set(dashboard.TRAIN_CORE)
    assert len(shown)==len(train)+len(model)-6
    assert manifest['training_main']==list(dashboard.TRAIN_CORE)
    assert set(manifest['training_details'])==shown
    view._to_model()


def test_eval_six_checkpoint_metrics_and_every_other_stat():
    view,manifest,train,model,val,test=fixture()
    panels=view.sections[1].panels
    assert isinstance(panels[0],wr.MarkdownPanel)
    assert 'chưa có kết quả thật' in panels[0].markdown
    assert [metric(p.y[0]) for p in panels[1:7]]==list(dashboard.EVAL_CORE)
    assert all(metric(p.x)=='time/true_transitions' for p in panels[1:7])
    assert isinstance(panels[7],wr.MarkdownPanel)
    assert all(isinstance(p,wr.LinePlot) for p in panels[8:])
    shown={metric(p.y[0]) for p in panels if isinstance(p,wr.LinePlot)}
    assert shown==set(val)-{'validation/evaluation_episodes'}
    assert 'validation/return/iqm' in shown
    assert 'validation/return/median' in shown
    assert 'validation/return/std' in shown
    assert len(shown)==60 and manifest['validation_pending']


def test_test_cannot_show_fabricated_zero_until_data_arrives():
    view,manifest,train,model,val,test=fixture()
    panels=view.sections[2].panels
    assert len(panels)==1 and isinstance(panels[0],wr.MarkdownPanel)
    assert 'không phải 0' in panels[0].markdown
    assert manifest['test_pending']


def test_real_test_scalars_priority_then_all_other_metrics():
    observed=list(dashboard.TEST_CORE)+[
        'test/return/iqm','test/ds_uav_ignorance_legal_mean/std',
        'test/evaluation_episodes',
    ]
    view,manifest,train,model,val,test=fixture(available_val=list(dashboard.EVAL_CORE),
                                               available_test=observed)
    eval_panels=view.sections[1].panels
    assert [metric(p.y[0]) for p in eval_panels[:6]]==list(dashboard.EVAL_CORE)
    assert isinstance(eval_panels[6],wr.MarkdownPanel)
    test_panels=view.sections[2].panels
    assert [metric(p.metric) for p in test_panels[:6]]==list(dashboard.TEST_CORE)
    assert isinstance(test_panels[6],wr.MarkdownPanel)
    rest=[metric(p.metric) for p in test_panels[7:]]
    assert set(rest)==set(observed)-set(dashboard.TEST_CORE)
    assert manifest['test_pending'] is False
    assert manifest['validation_pending'] is False
    view._to_model()


def test_all_61_real_test_metrics_are_kept_and_all_validation_metrics():
    train=list(dashboard.TRAIN_CORE)
    expected_test=[f'test/{m}/{stat}' for m in dashboard.MEASURES for stat in dashboard.STATS]
    expected_test.append('test/evaluation_episodes')
    expected_val=[f'validation/{m}/{stat}' for m in dashboard.MEASURES for stat in dashboard.STATS]
    expected_val.append('validation/evaluation_episodes')
    view,manifest,_,_,_,_=fixture(available_val=expected_val,available_test=expected_test)
    test_metrics={metric(p.metric) for p in view.sections[2].panels if isinstance(p,wr.ScalarChart)}
    eval_metrics={metric(p.y[0]) for p in view.sections[1].panels if isinstance(p,wr.LinePlot)}
    assert test_metrics==set(expected_test) and len(test_metrics)==61
    assert eval_metrics==set(expected_val) and len(eval_metrics)==61
    assert len(view.sections[2].panels)==62 # 61 real scalars + separator
    view._to_model()


def test_duplicate_or_missing_main_metrics_fails_closed():
    with pytest.raises(ValueError,match='Duplicate'):
        dashboard.core_and_details(['train/episode_return_mean']*2,dashboard.TRAIN_CORE)
    run=SimpleNamespace(id=dashboard.RUN_ID,
                        name='V157-MATD3-EP20000-STEP1000-S44',
                        state='running',url='https://wandb.ai/runs/example')
    with pytest.raises(ValueError,match='TRAINING metrics are missing'):
        dashboard.build(run,set(),[],[],[],[],[],[],{})


def test_core_panels_have_clear_scientific_units_and_readable_headers():
    view,manifest,train,model,val,test=fixture()
    titles=[p.title for p in view.sections[0].panels[:6]]
    assert titles==[
        'Episode return (mean)','Target discovery (%)','GCS delivery (%)',
        'Map coverage (%)','Full15 success (fraction 0–1)',
        'Safety failure (fraction 0–1)',
    ]
    eval_titles=[p.title for p in view.sections[1].panels[1:7]]
    assert eval_titles==[dashboard.CORE_TITLES[x] for x in dashboard.EVAL_CORE]
    assert '\\n' not in view.sections[1].panels[0].markdown
    assert '\n' in view.sections[1].panels[0].markdown
