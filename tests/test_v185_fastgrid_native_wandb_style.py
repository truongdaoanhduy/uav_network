"""Exact old FASTGRID native W&B style, preserving all V183 metric keys."""
from types import SimpleNamespace
from pathlib import Path
import pytest
import wandb_workspaces.reports.v2 as wr
from scripts.maintenance import v185_fastgrid_native_wandb_style as w


def metric_name(value):
    return getattr(value,'name',value)


def test_native_line_moving_average_from_historical_commit():
    train=w.line('train/episode_return_mean','Real train return',0,phase='train')
    val=w.line('validation/return/mean','Real validation return',0,phase='eval')
    for panel,factor,key in [(train,21,'train/episode_return_mean'),
                             (val,5,'validation/return/mean')]:
        assert isinstance(panel,wr.LinePlot)
        assert panel.smoothing_type=='average' and panel.smoothing_factor==factor
        assert panel.smoothing_show_original is False
        assert panel.groupby_rangefunc=='none'
        assert panel.max_runs_to_show==1
        assert panel.plot_type=='line'
        assert metric_name(panel.x)=='time/true_transitions'
        assert [metric_name(x) for x in panel.y]==[key]
        assert panel.line_widths[f'{w.RUN_ID}:{key}']==1.6


def test_three_sections_cover_every_available_metric_and_full_future_eval_test():
    # Explicit sample discovery inventory; no data fabricated for future phases.
    history={k:{'typeCounts':[{'type':'number','count':2}]} for k in (
        'train/episode_return_mean','train/delivery_pct_mean',
        'optimizer/critic_loss','reward_trace/reward_mean',
        'resources/gpu_0/vram_used_mib','safety/shield_intervention_mean',
        'time/true_transitions','time/vector_step',
        'model/actor_parameters_total')}
    train=sorted(k for k in history if k.startswith(w.TRAIN_PREFIXES))
    model=['model/actor_parameters_total']
    val=sorted({f'validation/{metric}/{stat}' for metric in w.MEASURES for stat in w.STATS}
               |{'validation/evaluation_episodes'})
    test=sorted({f'test/{metric}/{stat}' for metric in w.MEASURES for stat in w.STATS}
                |{'test/evaluation_episodes'})
    run=SimpleNamespace(id=w.RUN_ID,name='V157-MATD3-EP20000-STEP1000-S44',state='running',
                        url='https://wandb.ai/one/run')
    view,manifest=w.build(run,set(history),train,model,val,test,[],[])
    assert [len(s.panels) for s in view.sections]==[len(train)+len(model),61,61]
    assert all(s.layout_settings.columns==3 and s.layout_settings.rows==2 for s in view.sections)
    assert all(len(p.y)==1 for s in view.sections[:2] for p in s.panels if isinstance(p,wr.LinePlot))
    assert all(isinstance(p,wr.ScalarChart) for p in view.sections[2].panels)
    assert all(p.smoothing_factor==5 for p in view.sections[1].panels if isinstance(p,wr.LinePlot))
    assert manifest['validation_keys_logged_now']==[] and manifest['test_keys_logged_now']==[]
    assert manifest['historical_reference_commit']=='12bf3eadc29b53596e19a93e0169f2fbd76671b1'
    assert manifest['smoothing_train']=='average:21'
    assert view.runset_settings.pinned_runs
    view._to_model()


def test_detect_numeric_series_not_strings():
    assert w.numeric_key({'loss':{'typeCounts':[{'type':'number','count':5}]}},'loss')
    assert not w.numeric_key({'bad':{'typeCounts':[{'type':'string','count':5}]}},'bad')


def test_no_algorithms_scenario_or_training_files_changed_by_visualization():
    # Only training values already logged in V183 are displayed.
    root=Path(__file__).resolve().parents[1]
    s=(root/'scripts/maintenance/v185_fastgrid_native_wandb_style.py').read_text()
    assert 'wandb.log(' not in s
    assert 'run.log(' not in s
    assert 'trainer.' not in s
    assert 'run.summary[' not in s
    assert "RUN_ID='v1767ad3ed22d163'" in s
