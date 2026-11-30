"""FASTGRID-style episode-axis W&B first page, sourced from live V183 rows."""
from types import SimpleNamespace
import wandb_workspaces.reports.v2 as wr
from scripts.maintenance import v187_wandb_episode_axis as w


def norm(ref):return getattr(ref,'name',ref)


def test_training_episode_axes_are_true_and_not_derived():
    episode_metrics=(
        'train/episode_return_mean','train/local_target_discovery_pct_mean',
        'train/delivery_pct_mean','train/coverage_pct_mean',
        'train/gcs_delivered_coverage_pct_mean','train/team_coverage_legal_pct_mean',
        'train/step_training_reward_mean','safety/shield_intervention_mean',
        'termination/episode_timeout',
    )
    for key in episode_metrics:
        x,label=w.correct_x_axis(key,'train')
        assert x=='time/train_episodes' and label=='Training episode'
        plot=w.line(key,'Measured',0,phase='train',counts={'train':2})
        assert norm(plot.x)=='time/train_episodes'
        assert plot.title_x=='Training episode'
        assert plot.smoothing_type=='none'
    for key in ('optimizer/critic_loss','reward_trace/reward_mean',
                'resources/gpu_0/vram_used_mib','time/true_transitions'):
        x,label=w.correct_x_axis(key,'train')
        assert x=='time/true_transitions' and label=='Environment transitions'
    assert w.correct_x_axis('validation/return/mean','eval')[0]=='time/true_transitions'


def test_first_page_exactly_follows_fastgrid_six_scientific_metrics():
    expected=list(w.TRAIN_PRIORITY[:6])
    assert expected==[
        'train/episode_return_mean',
        'train/local_target_discovery_pct_mean',
        'train/delivery_pct_mean',
        'train/coverage_pct_mean',
        'train/gcs_delivered_coverage_pct_mean',
        'train/team_coverage_legal_pct_mean',
    ]
    run=SimpleNamespace(id=w.RUN_ID,name='V157-MATD3-EP20000-STEP1000-S44',
                        url='https://wandb.ai/truongdaoanhduy-uit/uav_search_target',
                        state='running')
    train=list(w.TRAIN_PRIORITY[:6])+['optimizer/critic_loss','reward_trace/reward_mean']
    val=[f'validation/{metric}/{stat}' for metric in w.MEASURES for stat in w.STATS]
    val.append('validation/evaluation_episodes')
    test=[f'test/{metric}/{stat}' for metric in w.MEASURES for stat in w.STATS]
    test.append('test/evaluation_episodes')
    view,manifest=w.build(run,set(train),train,[],val,test,[],[],
                          {'train':2,'reward':220,'optimizer':900,'resources':1000})
    assert len(view.sections)==3
    assert view.settings.x_axis=='time/train_episodes'
    assert [norm(panel.y[0]) for panel in view.sections[0].panels[:6]]==expected
    assert all(norm(panel.x)=='time/train_episodes' for panel in view.sections[0].panels[:6])
    assert norm(view.sections[0].panels[6].x)=='time/true_transitions'
    assert norm(view.sections[0].panels[7].x)=='time/true_transitions'
    assert len([p for p in view.sections[1].panels if isinstance(p,wr.LinePlot)])==60
    assert isinstance(view.sections[2].panels[0],wr.MarkdownPanel)
    assert manifest['test_pending'] and manifest['validation_pending']
    assert manifest['train_x'].startswith('time/train_episodes')
    view._to_model()


def test_metric_axis_is_actual_v183_logged_field_not_historical_fastgrid_field():
    assert w.correct_x_axis('train/episode_return_mean','train')[0]=='time/train_episodes'
    assert w.correct_x_axis('train/episode_return_mean','train')[0]!='episode/index'
    assert w.correct_x_axis('optimizer/critic_loss','train')[0]!='time/train_episodes'
