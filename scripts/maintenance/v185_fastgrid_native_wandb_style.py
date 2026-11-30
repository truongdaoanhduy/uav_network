#!/usr/bin/env python3
"""Reproduce FASTGRID native W&B plotting style for current V183 DS metrics.

Exact historical GitHub source commit: 12bf3eadc29b53596e19a93e0169f2fbd76671b1
Source path: uav_network/experiments/wandb_native_paper_workspace.py.
Only visualization changes: no data, algorithm or Kaggle training changes.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import wandb
import wandb_workspaces.workspaces as ws
import wandb_workspaces.reports.v2 as wr

PROJECT='truongdaoanhduy-uit/uav_search_target'
RUN_ID='v1767ad3ed22d163'
STEM=Path('/home/aduy/Downloads/UAV_WANDB_V183_THREE_SECTION_WORKSPACE')
TITLE='UAV V183 - Full TRAINING EVAL TEST - All Metrics'
TRAIN_PREFIXES=('train/','optimizer/','reward_trace/','safety/','termination/','resources/','time/')
MEASURES=('return','gcs_delivery_pct','team_coverage_pct','team_coverage_legal_pct',
          'gcs_delivered_coverage_pct','gcs_delivered_coverage_legal_pct',
          'full15_success','false_confirmed_cells','safety_failed','battery_pct',
          'length','local_targets_found','local_target_discovery_pct',
          'ds_uav_ignorance_legal_mean','ds_gcs_ignorance_legal_mean')
STATS=('mean','iqm','median','std')
TRAIN_PRIORITY=(
    # Prioritize metrics with enough time-series samples for immediately
    # readable curves; per-episode aggregates appear after these.
    'reward_trace/reward_mean',
    'optimizer/actor_loss',
    'optimizer/critic_loss',
    'train/step_training_reward_mean',
    'train/step_environment_reward_mean',
    'resources/gpu_0/utilization_pct',
    'safety/shield_intervention_mean',
    'train/episode_return_mean',
    'train/local_target_discovery_pct_mean',
    'train/delivery_pct_mean',
    'train/coverage_pct_mean',
    'train/gcs_delivered_coverage_pct_mean',
    'train/local_targets_found_mean',
    'train/full15_success_rate',
    'train/team_coverage_legal_pct_mean',
)
TEST_MEASURE_PRIORITY=('return','local_target_discovery_pct','gcs_delivery_pct',
                       'team_coverage_pct','team_coverage_legal_pct',
                       'gcs_delivered_coverage_pct')


def numeric_key(history_keys:dict,k:str)->bool:
    v=history_keys.get(k,{})
    return any(t.get('type') in ('number','integer') for t in v.get('typeCounts',[]))


def layout(idx:int)->wr.Layout:
    return wr.Layout(x=8*(idx%3),y=6*(idx//3),w=8,h=6)


def pretty(k:str)->str:
    return k.replace('_',' ').replace('/',' / ').title()


def line(metric:str,title:str,idx:int,*,phase:str)->wr.LinePlot:
    """Native FASTGRID moving average, adapted to V183's recorded X-axis."""
    assert phase in ('train','eval') and '/' in metric
    return wr.LinePlot(
        title=title,x='time/true_transitions',y=[metric],
        title_x='Environment transitions',title_y=title,
        plot_type='line',smoothing_type='average',
        smoothing_factor=21 if phase=='train' else 5,
        smoothing_show_original=False,
        groupby_rangefunc='none',max_runs_to_show=1,
        point_visualization_method='sampling',
        line_widths={f'{RUN_ID}:{metric}':1.6},
        font_size='medium',legend_position='south',layout=layout(idx))

def scalar(metric:str,idx:int)->wr.ScalarChart:
    return wr.ScalarChart(title=pretty(metric),metric=metric,
                          font_size='medium',layout=layout(idx))


def discover(api:wandb.Api):
    run=api.run(f'{PROJECT}/{RUN_ID}')
    hist=run.history_keys.get('keys',{})
    numeric={k for k in hist if numeric_key(hist,k)}
    summary=dict(run.summary)
    numeric |= {k for k,v in summary.items() if isinstance(v,(int,float))
                and not isinstance(v,bool) and math.isfinite(v)}
    train=sorted(k for k in numeric if k.startswith(TRAIN_PREFIXES))
    # The only extra TRAIN scalar metrics are static model counts, plotted as cards.
    model=sorted(k for k in numeric if k.startswith('model/'))
    available_val=sorted(k for k in numeric if k.startswith('validation/'))
    available_test=sorted(k for k in numeric if k.startswith('test/'))
    expected_val={f'validation/{metric}/{stat}' for metric in MEASURES for stat in STATS}
    expected_test={f'test/{metric}/{stat}' for metric in MEASURES for stat in STATS}
    expected_val.add('validation/evaluation_episodes')
    expected_test.add('test/evaluation_episodes')
    # The source v151_tracking.py emits these, but they may not exist until
    # post-training Val100 and Test1000. Never generate fake results.
    val=sorted(expected_val | set(available_val))
    test=sorted(expected_test | set(available_test))
    return run,numeric,train,model,val,test,available_val,available_test


def build(run,numeric,train,model,val,test,available_val,available_test):
    training=sorted(train,key=lambda m:(0,TRAIN_PRIORITY.index(m)) if m in TRAIN_PRIORITY else (1,m))
    train_panels=[line(k,pretty(k),i,phase='train') for i,k in enumerate(training)]
    train_panels.extend(scalar(k,len(train_panels)+i) for i,k in enumerate(model))
    # Each actual validation statistic gets a separate native FASTGRID line.
    # Mean, IQM, median, std must not be averaged across different quantities.
    priority=(*TEST_MEASURE_PRIORITY,
              *(metric for metric in MEASURES if metric not in TEST_MEASURE_PRIORITY))
    val_order=[f'validation/{metric}/{stat}' for stat in STATS
               for metric in priority if f'validation/{metric}/{stat}' in val]
    val_order += [k for k in val if k not in val_order]
    val_panels=[]
    for k in val_order:
        if k=='validation/evaluation_episodes':
            val_panels.append(scalar(k,len(val_panels)))
        else:
            val_panels.append(line(k,pretty(k),len(val_panels),phase='eval'))
    # TEST is terminal-only: use scalar cards in 3 columns, not fake lines.
    order=list(TEST_MEASURE_PRIORITY)+[m for m in MEASURES if m not in TEST_MEASURE_PRIORITY]
    test_order=[f'test/{metric}/{stat}' for stat in STATS for metric in order if f'test/{metric}/{stat}' in test]
    test_order.extend(k for k in test if k not in test_order)
    test_panels=[scalar(k,i) for i,k in enumerate(test_order)]
    settings=ws.WorkspaceSettings(x_axis='time/true_transitions',smoothing_type='none',
       smoothing_weight=0,max_runs=1,tooltip_color_run_names=True,
       point_visualization_method='bucketing',sort_panels_alphabetically=False)
    columns=ws.SectionLayoutSettings(columns=3,rows=2)
    sections=[ws.Section(name='01 | TRAINING - All logged metrics',panels=train_panels,
                         is_open=True,layout_settings=columns),
              ws.Section(name='02 | EVAL - Paired validation (after training)',panels=val_panels,
                         is_open=True,layout_settings=columns),
              ws.Section(name='03 | TEST - Final held-out 1000 episodes',panels=test_panels,
                         is_open=True,layout_settings=columns)]
    selected=ws.RunsetSettings(query=run.name,regex_query=False,
        pinned_runs=[run.id],run_settings={run.id:ws.RunSettings(color='#E879CB')},
        pinned_columns=['run:displayName','run:state','summary:train/training_episodes_completed',
                        'config:algorithm','config:envs'])
    workspace=ws.Workspace(entity='truongdaoanhduy-uit',project='uav_search_target',
                           name=TITLE,sections=sections,settings=settings,
                           runset_settings=selected,auto_generate_panels=False)
    expected_train=set(training)|set(model)
    actual_train=set(metric for p in train_panels if isinstance(p,wr.LinePlot) for metric in p.y)
    actual_train|={p.metric for p in train_panels if isinstance(p,wr.ScalarChart)}
    actual_val=set(metric for p in val_panels if isinstance(p,wr.LinePlot) for metric in p.y)
    actual_val|={p.metric for p in val_panels if isinstance(p,wr.ScalarChart)}
    actual_test={p.metric for p in test_panels if isinstance(p,wr.ScalarChart)}
    assert actual_train==expected_train, (len(actual_train),len(expected_train),expected_train-actual_train)
    assert actual_val==set(val),(len(actual_val),len(val),set(val)-actual_val)
    assert actual_test==set(test),(len(actual_test),len(test),set(test)-actual_test)
    return workspace,{
      'source_run':run.id,'run_state':run.state,'source_run_url':run.url,
      'workspace_title':TITLE,'section_names':[s.name for s in sections],
      'panels_per_section':[len(s.panels) for s in sections],
      'training_metric_keys':training,'model_scalar_keys':model,
      'validation_metric_keys':val,'test_metric_keys':test,
      'validation_keys_logged_now':available_val,
      'test_keys_logged_now':available_test,
      'smoothing_visualization_only':True,
      'historical_reference_commit':'12bf3eadc29b53596e19a93e0169f2fbd76671b1',
      'historical_source':'uav_network/experiments/wandb_native_paper_workspace.py',
      'train_x':'time/true_transitions','eval_x':'time/true_transitions',
      'smoothing_train':'average:21','smoothing_eval':'average:5',
      'summary':'Historical FASTGRID native moving-average smoothing (training 21, eval 5), one actual metric per line, V183 transitions axis; TEST scalar charts, no metric edits.'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--apply',action='store_true',help='Save a NEW W&B view; does not replace any existing workspace')
    args=parser.parse_args()
    api=wandb.Api(timeout=30)
    plan=build(*discover(api))
    view,manifest=plan
    # Validate SDK serialization before any remote write.
    model=view._to_model()
    assert len(view.sections)==3
    assert all(s.pinned is False for s in view.sections)
    prior={}
    if STEM.with_suffix('.json').is_file():
        prior=json.loads(STEM.with_suffix('.json').read_text())
    existing_url=prior.get('saved_view_url') if prior.get('saved_to_wandb') else None
    manifest['saved_view_url']=existing_url
    manifest['saved_to_wandb']=bool(existing_url)
    print('PLAN',json.dumps({k:manifest[k] for k in ('source_run','run_state','panels_per_section','validation_keys_logged_now','test_keys_logged_now')},ensure_ascii=False))
    if not args.apply:
        STEM.with_suffix('.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
        print('VALIDATED_LOCAL_PLAN',STEM.with_suffix('.json'))
        return
    if existing_url:
        saved=ws.Workspace.from_url(existing_url)
        if saved.name != TITLE or saved.entity != 'truongdaoanhduy-uit' or saved.project != 'uav_search_target':
            raise ValueError('Refuse to modify an unrelated W&B saved view')
        saved.sections=view.sections
        saved.settings=view.settings
        saved.runset_settings=view.runset_settings
        view=saved
    view.save()
    manifest['saved_view_url']=view.url
    manifest['saved_to_wandb']=True
    STEM.with_suffix('.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print('SAVED_VIEW_URL',view.url)
    print('SAVED_VIEW_PANELS',[len(s.panels) for s in view.sections])

if __name__=='__main__':main()
