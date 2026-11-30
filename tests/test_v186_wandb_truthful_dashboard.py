"""V186: no fabricated EVAL/TEST zeros, and no aggressive smoothing with 2 samples."""
from types import SimpleNamespace
import math
import wandb_workspaces.reports.v2 as wr
from scripts.maintenance import v186_wandb_truthful_train_eval_test as dash


def name(v):return getattr(v,'name',v)


def test_adaptive_smoothing_matches_observed_v183_density():
    counts={'train':2,'reward':230,'optimizer':908,'resources':1000}
    assert dash.smoothing_style('train/episode_return_mean',counts)==('none',None)
    assert dash.smoothing_style('train/delivery_pct_mean',counts)==('none',None)
    assert dash.smoothing_style('safety/shield_intervention_mean',counts)==('none',None)
    assert dash.smoothing_style('reward_trace/reward_mean',counts)==('average',11)
    assert dash.smoothing_style('optimizer/critic_loss',counts)==('average',21)
    assert dash.smoothing_style('resources/gpu_0/utilization_pct',counts)==('average',7)
    assert dash.smoothing_style('time/true_transitions',counts)==('none',None)
    sparse=dash.line('train/episode_return_mean','Return',0,phase='train',counts=counts)
    dense=dash.line('reward_trace/reward_mean','Reward',0,phase='train',counts=counts)
    assert sparse.smoothing_type=='none'
    assert sparse.smoothing_factor is None
    assert dense.smoothing_type=='average' and dense.smoothing_factor==11
    assert sparse.point_visualization_method=='bucketing-gorilla'
    assert dense.point_visualization_method=='bucketing-gorilla'
    assert name(sparse.x)=='time/true_transitions'


def fixtures(available_val=(),available_test=()):
    train=['train/episode_return_mean','reward_trace/reward_mean','optimizer/critic_loss']
    model=['model/actor_parameters_total']
    val=[f'validation/{m}/{stat}' for m in dash.MEASURES for stat in dash.STATS]
    val.append('validation/evaluation_episodes')
    test=[f'test/{m}/{stat}' for m in dash.MEASURES for stat in dash.STATS]
    test.append('test/evaluation_episodes')
    run=SimpleNamespace(id=dash.RUN_ID,name='V157-MATD3-EP20000-STEP1000-S44',
                        state='running',url='https://wandb.ai/sample')
    counts={'train':2,'reward':230,'optimizer':908,'resources':1000}
    return dash.build(run,set(train)|set(model),train,model,val,test,
                      list(available_val),list(available_test),counts)


def test_missing_eval_does_not_render_zero_and_has_pending_status():
    view,manifest=fixtures()
    assert len(view.sections)==3
    assert [len(s.panels) for s in view.sections]==[4,61,1]
    assert isinstance(view.sections[1].panels[0],wr.MarkdownPanel)
    assert isinstance(view.sections[2].panels[0],wr.MarkdownPanel)
    assert 'No `validation/*` metrics have been logged yet' in view.sections[1].panels[0].markdown
    assert 'No `test/*` values exist yet' in view.sections[2].panels[0].markdown
    assert not any(isinstance(p,wr.ScalarChart) for p in view.sections[1].panels)
    assert not any(isinstance(p,wr.ScalarChart) for p in view.sections[2].panels)
    assert len([p for p in view.sections[1].panels if isinstance(p,wr.LinePlot)])==60
    assert manifest['validation_pending'] and manifest['test_pending']
    assert view.sections[1].panels[0].layout.w==24
    view._to_model()


def test_actual_eval_and_test_replace_pending_without_inventing_other_values():
    actual_val=['validation/return/mean','validation/gcs_delivery_pct/mean']
    actual_test=['test/return/mean','test/gcs_delivery_pct/mean']
    view,manifest=fixtures(actual_val,actual_test)
    assert len(view.sections[1].panels)==60  # 60 stats; count metric not yet logged
    assert all(isinstance(p,wr.LinePlot) for p in view.sections[1].panels)
    assert [name(p.metric) for p in view.sections[2].panels]==actual_test
    assert all(isinstance(p,wr.ScalarChart) for p in view.sections[2].panels)
    assert not manifest['validation_pending'] and not manifest['test_pending']
    assert len(manifest['test_keys_logged_now'])==2
    view._to_model()


def test_count_based_on_real_history_rows_not_wandb_typecounts():
    history={
        'train/episode_return_mean':[{'train/episode_return_mean':-20},{'train/episode_return_mean':-10}],
        'reward_trace/reward_mean':[{'reward_trace/reward_mean':0.1}]*150,
        'optimizer/critic_loss':[{'optimizer/critic_loss':3.0}]*900,
        'resources/gpu_0/utilization_pct':[{'resources/gpu_0/utilization_pct':65}]*1000,
    }
    class Run:
        def history(self,*,keys,samples,pandas):
            assert samples==1500 and not pandas
            return history[keys[0]]
    assert dash.observed_family_counts(Run())=={
        'train':2,'reward':150,'optimizer':900,'resources':1000}
