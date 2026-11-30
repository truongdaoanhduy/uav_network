#!/usr/bin/env python3
"""V188 focused 3-phase W&B: core six indicators then all scientific details.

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
    # First page follows the FASTGRID source's scientific metrics order.
    'train/episode_return_mean',
    'train/local_target_discovery_pct_mean',
    'train/delivery_pct_mean',
    'train/coverage_pct_mean',
    'train/gcs_delivered_coverage_pct_mean',
    'train/team_coverage_legal_pct_mean',
    'train/step_training_reward_mean',
    'train/step_environment_reward_mean',
    'train/full15_success_rate',
    'train/local_targets_found_mean',
    'train/battery_end_pct_mean',
    'safety/shield_intervention_mean',
    # Per-step telemetry remains, without inventing episode coordinates.
    'reward_trace/reward_mean',
    'optimizer/actor_loss',
    'optimizer/critic_loss',
    'resources/gpu_0/utilization_pct',
)
TEST_MEASURE_PRIORITY=('return','local_target_discovery_pct','gcs_delivery_pct',
                       'team_coverage_pct','team_coverage_legal_pct',
                       'gcs_delivered_coverage_pct')

# Same mission-first research priorities; all other metric keys are preserved.
TRAIN_CORE=(
    'train/episode_return_mean',
    'train/local_target_discovery_pct_mean',
    'train/delivery_pct_mean',
    'train/coverage_pct_mean',
    'train/full15_success_rate',
    'train/safety_failed_rate',
)
EVAL_CORE=(
    'validation/full15_success/mean',
    'validation/gcs_delivery_pct/mean',
    'validation/team_coverage_pct/mean',
    'validation/return/mean',
    'validation/local_target_discovery_pct/mean',
    'validation/safety_failed/mean',
)
TEST_CORE=tuple('test/'+key.split('/',1)[1] for key in EVAL_CORE)

CORE_TITLES={
    'train/episode_return_mean':'Episode return (mean)',
    'train/local_target_discovery_pct_mean':'Target discovery (%)',
    'train/delivery_pct_mean':'GCS delivery (%)',
    'train/coverage_pct_mean':'Map coverage (%)',
    'train/full15_success_rate':'Full15 success (fraction 0–1)',
    'train/safety_failed_rate':'Safety failure (fraction 0–1)',
    'validation/full15_success/mean':'Validation Full15 success (fraction 0–1)',
    'validation/gcs_delivery_pct/mean':'Validation GCS delivery (%)',
    'validation/team_coverage_pct/mean':'Validation Team coverage (%)',
    'validation/return/mean':'Validation episode return (mean)',
    'validation/local_target_discovery_pct/mean':'Validation discovery (%)',
    'validation/safety_failed/mean':'Validation safety failure (fraction 0–1)',
    'test/full15_success/mean':'Test Full15 success (fraction 0–1)',
    'test/gcs_delivery_pct/mean':'Test GCS delivery (%)',
    'test/team_coverage_pct/mean':'Test Team coverage (%)',
    'test/return/mean':'Test episode return (mean)',
    'test/local_target_discovery_pct/mean':'Test discovery (%)',
    'test/safety_failed/mean':'Test safety failure (fraction 0–1)',
}



def core_and_details(keys:list[str],core:tuple[str,...])->tuple[list[str],list[str]]:
    """No replacement, no dropping measured metrics and no duplicate panels."""
    if len(set(keys))!=len(keys):
        raise ValueError('Duplicate W&B metric keys')
    present=set(keys)
    main=[key for key in core if key in present]
    detail=[key for key in keys if key not in set(main)]
    assert set(main).isdisjoint(detail) and set(main)|set(detail)==present
    return main,detail


def separator(phase:str,detail_count:int,pending:bool=False)->wr.MarkdownPanel:
    # Markdown panel is explanatory decoration; never supplies fake metrics.
    first_row=3 if pending else 0
    y=6*(first_row//3+2)
    return wr.MarkdownPanel(
        markdown=(f'### {phase} · CHI TIẾT ({detail_count} metric còn lại)\n'
                  'Giữ toàn bộ metrics thật cho phân tích lỗi, báo cáo paper và so sánh ablation. '
                  'Chỉ làm mượt ở giao diện W&B, không thay đổi dữ liệu. '),
        layout=wr.Layout(x=0,y=y,w=24,h=4),
    )



def numeric_key(history_keys:dict,k:str)->bool:
    v=history_keys.get(k,{})
    return any(t.get('type') in ('number','integer') for t in v.get('typeCounts',[]))


def layout(idx:int)->wr.Layout:
    return wr.Layout(x=8*(idx%3),y=6*(idx//3),w=8,h=6)


def pretty(k:str)->str:
    return k.replace('_',' ').replace('/',' / ').title()


def smoothing_style(metric:str,counts:dict)->tuple[str,int|None]:
    """Averaging window never exceeds the observed sample density.

    W&B's history_keys.typeCounts is NOT the number of history rows.
    Group counts are measured with history(keys=[representative], samples=...)
    to avoid mistaking two summary-style episode points for a full curve.
    """
    if metric.startswith(('train/','safety/','termination/')):
        family='train'
    elif metric.startswith('reward_trace/'):
        family='reward'
    elif metric.startswith('optimizer/'):
        family='optimizer'
    elif metric.startswith('resources/'):
        family='resources'
    elif metric.startswith('time/'):
        return 'none',None
    else:
        family='train'
    count=int(counts.get(family,0))
    if count<8:return 'none',None
    if count<40:return 'average',3
    if count<150:return 'average',5
    if count<500:return 'average',11
    if family=='resources':return 'average',7
    return 'average',21


def correct_x_axis(metric:str,phase:str)->tuple[str,str]:
    """Use measured episode counts only where logged with that same metric.

    train/safety/termination are logged by progress rows with
    time/train_episodes. Reward/optimizer/resources are independent streams.
    """
    if phase=='train' and metric.startswith(('train/','safety/','termination/')):
        return 'time/train_episodes','Training episode'
    return 'time/true_transitions','Environment transitions'


def line(metric:str,title:str,idx:int,*,phase:str,counts:dict|None=None)->wr.LinePlot:
    """Native W&B line plot with FASTGRID episode X for actual episode rows."""
    assert phase in ('train','eval') and '/' in metric
    method,window = ('average',5) if phase=='eval' else smoothing_style(metric,counts or {})
    x_axis,x_label=correct_x_axis(metric,phase)
    values=dict(
        title=title,x=x_axis,y=[metric],
        title_x=x_label,title_y=title,
        plot_type='line',smoothing_type=method,
        smoothing_show_original=False,
        groupby_rangefunc='none',max_runs_to_show=1,
        # Sampling plotted only a tiny subset; Gorilla preserves actual peaks.
        point_visualization_method='bucketing-gorilla',
        line_widths={f'{RUN_ID}:{metric}':1.8},
        font_size='medium',legend_position='south',layout=layout(idx),
    )
    if window is not None:values['smoothing_factor']=window
    return wr.LinePlot(**values)


def observed_family_counts(run)->dict:
    """Measure current true W&B history sample densities, with no run writes."""
    reps={
        'train':'train/episode_return_mean',
        'reward':'reward_trace/reward_mean',
        'optimizer':'optimizer/critic_loss',
        'resources':'resources/gpu_0/utilization_pct',
    }
    counts={}
    for family,key in reps.items():
        try:
            rows=run.history(keys=[key],samples=1500,pandas=False)
            counts[family]=sum(1 for row in rows if isinstance(row.get(key),(int,float))
                               and math.isfinite(row[key]))
        except (RuntimeError,ValueError,KeyError,TypeError):
            # Fail closed: do NOT apply aggressive smoothing without evidence.
            counts[family]=0
    return counts


def scalar(metric:str,idx:int)->wr.ScalarChart:
    return wr.ScalarChart(title=CORE_TITLES.get(metric,pretty(metric)),metric=metric,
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
    family_counts=observed_family_counts(run)
    return run,numeric,train,model,val,test,available_val,available_test,family_counts


def build(run,numeric,train,model,val,test,available_val,available_test,family_counts=None):
    family_counts=family_counts or {}
    # TRAINING — six science/mission outcome charts first; every other real
    # metric (including optimizer, reward, resources and model counts) remains.
    train_main,train_detail=core_and_details(list(train),TRAIN_CORE)
    if len(train_main)!=6:
        raise ValueError('One or more canonical V183 TRAINING metrics are missing')
    train_detail=sorted(train_detail,key=lambda m:
        (0,TRAIN_PRIORITY.index(m)) if m in TRAIN_PRIORITY else (1,m))
    train_panels=[line(k,CORE_TITLES[k],i,phase='train',counts=family_counts)
                  for i,k in enumerate(train_main)]
    train_panels.append(separator('TRAINING',len(train_detail)+len(model)))
    detail_offset=9  # two core rows + full-width separator
    train_panels.extend(line(k,pretty(k),detail_offset+i,phase='train',counts=family_counts)
                        for i,k in enumerate(train_detail))
    train_panels.extend(scalar(k,detail_offset+len(train_detail)+i)
                        for i,k in enumerate(model))

    # EVAL — six checkpoint-quality curves first, followed by every other
    # validation statistic (including IQM/median/std). No invented values.
    val_main,val_detail=core_and_details(list(val),EVAL_CORE)
    if len(val_main)!=6:
        raise ValueError('The expected V183 validation metric schema is incomplete')
    priority=(*TEST_MEASURE_PRIORITY,
              *(metric for metric in MEASURES if metric not in TEST_MEASURE_PRIORITY))
    stat_priority=[f'validation/{metric}/{stat}' for stat in STATS
                   for metric in priority]
    val_detail.sort(key=lambda k:(0,stat_priority.index(k))
                    if k in stat_priority else (1,k))
    val_pending=not bool(available_val)
    val_panels=[]
    if val_pending:
        val_panels.append(wr.MarkdownPanel(
            markdown=('### EVAL chưa có kết quả thật\n'
                      'Val100 chạy trên các actor checkpoint **sau khi training kết thúc**. '
                      'Đồ thị trống không có nghĩa mô hình đạt 0. '
                      'Khi dữ liệu `validation/*` xuất hiện, đường sẽ được vẽ.'),
            layout=wr.Layout(x=0,y=0,w=24,h=4)))
    val_offset=3 if val_pending else 0
    val_panels.extend(line(k,CORE_TITLES[k],val_offset+i,phase='eval')
                      for i,k in enumerate(val_main))
    val_detail_plotted=[k for k in val_detail
                        if k!='validation/evaluation_episodes' or k in available_val]
    val_panels.append(separator('EVAL',len(val_detail_plotted),pending=val_pending))
    val_panels.extend(line(k,pretty(k),val_offset+9+i,phase='eval')
                      for i,k in enumerate(val_detail_plotted))

    # TEST — missing W&B scalar fields render as false zeros: create cards only
    # after values are actually in the run, not from the expected schema.
    test_main,test_detail=core_and_details(list(test),TEST_CORE)
    available_test_set=set(available_test)
    test_main_available=[k for k in test_main if k in available_test_set]
    test_detail_available=[k for k in test_detail if k in available_test_set]
    if available_test:
        test_panels=[scalar(k,i) for i,k in enumerate(test_main_available)]
        test_panels.append(separator('TEST',len(test_detail_available)))
        test_panels.extend(scalar(k,9+i) for i,k in enumerate(test_detail_available))
    else:
        test_panels=[wr.MarkdownPanel(
            markdown=('### TEST chưa có kết quả — không phải 0\n'
                      'Chỉ thực hiện **Test1000 held-out** sau khi chọn best checkpoint '
                      'bằng Val100. Các ô kết quả sẽ được tạo từ `test/*` có thật. '
                      'Chạy lại script dashboard sau khi TEST được ghi lên W&B.'),
            layout=wr.Layout(x=0,y=0,w=24,h=4))]

    settings=ws.WorkspaceSettings(
        x_axis='time/train_episodes',smoothing_type='none',smoothing_weight=0,
        max_runs=1,tooltip_color_run_names=True,
        point_visualization_method='bucketing',sort_panels_alphabetically=False)
    columns=ws.SectionLayoutSettings(columns=3,rows=2)
    sections=[
        ws.Section(name='01 | TRAINING - 6 chỉ số chính + chi tiết',
                   panels=train_panels,is_open=True,layout_settings=columns),
        ws.Section(name='02 | EVAL - 6 tiêu chí chọn checkpoint + chi tiết',
                   panels=val_panels,is_open=True,layout_settings=columns),
        ws.Section(name='03 | TEST - 6 kết quả chính + chi tiết',
                   panels=test_panels,is_open=True,layout_settings=columns),
    ]
    selected=ws.RunsetSettings(
        query=run.name,regex_query=False,pinned_runs=[run.id],
        run_settings={run.id:ws.RunSettings(color='#E879CB')},
        pinned_columns=['run:displayName','run:state',
                        'summary:train/training_episodes_completed',
                        'config:algorithm','config:envs'])
    workspace=ws.Workspace(
        entity='truongdaoanhduy-uit',project='uav_search_target',
        name=TITLE,sections=sections,settings=settings,
        runset_settings=selected,auto_generate_panels=False)
    actual_train={m for p in train_panels if isinstance(p,wr.LinePlot) for m in p.y}
    actual_train|={p.metric for p in train_panels if isinstance(p,wr.ScalarChart)}
    actual_val={m for p in val_panels if isinstance(p,wr.LinePlot) for m in p.y}
    actual_test={p.metric for p in test_panels if isinstance(p,wr.ScalarChart)}
    assert actual_train==set(train)|set(model)
    assert actual_val==set(val)-({'validation/evaluation_episodes'}
                                 if 'validation/evaluation_episodes' not in available_val else set())
    assert actual_test==available_test_set
    return workspace,{
        'source_run':run.id,'run_state':run.state,'source_run_url':run.url,
        'workspace_title':TITLE,'section_names':[s.name for s in sections],
        'panels_per_section':[len(s.panels) for s in sections],
        'training_metric_keys':train_main+train_detail,'model_scalar_keys':model,
        'training_main':train_main,'training_details':train_detail+list(model),
        'validation_metric_keys':val,'test_metric_keys':test,
        'validation_main':val_main,'validation_details':val_detail_plotted,
        'test_main':test_main,'test_details':test_detail,
        'test_keys_logged_now':available_test,
        'validation_keys_logged_now':available_val,
        'family_sample_counts':family_counts,
        'validation_pending':val_pending,'test_pending':not bool(available_test),
        'smoothing_visualization_only':True,
        'reference_run':'59042708',
        'historical_reference_commit':'12bf3eadc29b53596e19a93e0169f2fbd76671b1',
        'train_x':'time/train_episodes for real progress rows',
        'eval_x':'time/true_transitions for deferred checkpoints',
        'other_x':'time/true_transitions for optimizer, reward, GPU',
        'summary':'Only three top-level sections, six core metrics first and all others in detailed subsections. No fabricated tests or metrics.',
    }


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
