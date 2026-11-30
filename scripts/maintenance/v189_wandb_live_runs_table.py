#!/usr/bin/env python3
"""Build a safe W&B Saved View with LIVE, source-backed run-table columns.

The personal Workspace (nwuser*) is not writable with wandb_workspaces API.
Do not patch or resume the active V183 Kaggle run to simulate refreshing.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import wandb
import wandb_workspaces.workspaces as ws
import wandb_workspaces.reports.v2 as wr

ENTITY='truongdaoanhduy-uit'
PROJECT='uav_search_target'
NAME='UAV Network - LIVE Runs Table (Train, Val, Test)'
AUDIT=Path('/home/aduy/Downloads/UAV_WANDB_V189_LIVE_RUNS_TABLE.json')
COLUMNS=(
    'run:displayName',
    'run:state',
    'summary:_runtime',
    'summary:train/training_episodes_completed',
    'summary:train/episode_return_mean',
    'summary:validation/return/mean',
    'summary:test/return/mean',
    'summary:gpu_eval_periodic/mean_return',
    'summary:gpu_final/mean_return',
    'summary:train/local_target_discovery_pct_mean',
    'summary:train/delivery_pct_mean',
    'summary:train/coverage_pct_mean',
    'config:algorithm',
    'config:envs',
    'config:kaggle_url',
)
DESCRIPTION='''# LIVE RUNS: training, evaluation, and test episodic return

**Lưu ý:** Các cột được lấy trực tiếp từ **live W&B Summary**, không lấy các alias `Episodes` hay `Runtime` cũ đã bị đứng.

- **Episode thực:** `train/training_episodes_completed` (đếm số episode đã kết thúc).
- **Runtime (giây):** `_runtime`; số này do W&B cập nhật, không phải chuỗi `Runtime` cũ.
- **Training episodic reward:** `train/episode_return_mean` (mỗi episode tổng reward rồi lấy trung bình).
- **Validation episodic reward:** `validation/return/mean` (Val100, sẽ **trống** trước khi deferred evaluation thực sự chạy).
- **Final Test reward:** `test/return/mean` (Test1000, trống cho đến khi test thực sự hoàn tất).
- **FASTGRID cũ:** `gpu_eval_periodic/mean_return`, `gpu_final/mean_return` dùng namespace cũ, không được lấy thay cho V183.

**User Personal Workspace** (`nwuser...`) khác với Saved View này. Không thay đổi dữ liệu, không sửa/trộn metric, không khởi chạy lại Kaggle.
'''


def build()->ws.Workspace:
    assert len(COLUMNS)==len(set(COLUMNS))
    settings=ws.WorkspaceSettings(max_runs=200,sort_panels_alphabetically=False)
    runset=ws.RunsetSettings(query='',regex_query=False, pinned_columns=list(COLUMNS))
    return ws.Workspace(
        entity=ENTITY,project=PROJECT,name=NAME,settings=settings,
        runset_settings=runset,auto_generate_panels=False,
        sections=[ws.Section(
            name='About live columns and deferred evaluation',
            is_open=True,
            layout_settings=ws.SectionLayoutSettings(columns=3,rows=2),
            panels=[wr.MarkdownPanel(markdown=DESCRIPTION,layout=wr.Layout(x=0,y=0,w=24,h=6))],
        )],
    )


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--apply',action='store_true',help='Create/update ONLY this separate Saved View')
    a=p.parse_args()
    api=wandb.Api(timeout=22)
    live=api.run(f'{ENTITY}/{PROJECT}/v1767ad3ed22d163')
    s=dict(live.summary)
    assert live.config.get('algorithm')=='matd3' and live.config.get('envs')==4096
    assert isinstance(s.get('train/training_episodes_completed'),(int,float))
    assert isinstance(s.get('_runtime'),(int,float))
    report={'view_name':NAME,'columns':list(COLUMNS),'live_run':live.id,'state':live.state,
            'progress_episodes':s.get('train/training_episodes_completed'),
            'stale_alias_episodes':s.get('Episodes'),'stale_alias_runtime':s.get('Runtime'),
            'live_runtime_seconds':s.get('_runtime'),
            'train_episode_return':s.get('train/episode_return_mean'),
            'validation_return':s.get('validation/return/mean'),
            'test_return':s.get('test/return/mean'),
            'personal_workspace_untouched':True,
            'saved_view_url':None}
    if AUDIT.exists():
        prev=json.loads(AUDIT.read_text())
        report['saved_view_url']=prev.get('saved_view_url')
    view=build()
    view._to_model()
    if a.apply:
        if report['saved_view_url']:
            old=ws.Workspace.from_url(report['saved_view_url'])
            if (old.name,old.entity,old.project)!=(NAME,ENTITY,PROJECT):
                raise ValueError('Refuse to overwrite unrelated view')
            old.sections=view.sections
            old.settings=view.settings
            old.runset_settings=view.runset_settings
            view=old
        view.save()
        report['saved_view_url']=view.url
    AUDIT.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('LIVE_EVIDENCE',report)
    print('RUN_TABLE_VIEW',report['saved_view_url'])


if __name__=='__main__':main()
