"""V189 live W&B table column source, backward compatibility and no fake eval."""
import inspect
from pathlib import Path
import wandb_workspaces.workspaces as ws
import wandb_workspaces.reports.v2 as wr
from scripts.maintenance import v189_wandb_live_runs_table as live


def test_view_provides_exact_live_progress_runtime_and_episodic_return_keys():
    view=live.build()
    cols=view.runset_settings.pinned_columns
    assert len(cols)==len(set(cols))==15
    assert cols[:5]==[
        'run:displayName', 'run:state', 'summary:_runtime',
        'summary:train/training_episodes_completed',
        'summary:train/episode_return_mean',
    ]
    assert 'summary:validation/return/mean' in cols
    assert 'summary:test/return/mean' in cols
    assert 'summary:gpu_eval_periodic/mean_return' in cols
    assert 'summary:gpu_final/mean_return' in cols
    assert 'config:kaggle_url' in cols
    assert 'summary:Episodes' not in cols
    assert 'summary:Runtime' not in cols
    assert view.runset_settings.query==''
    assert view.settings.max_runs>=122
    assert view.name==live.NAME
    view._to_model()


def test_no_false_eval_or_test_if_deferred():
    assert 'chưa chạy' not in live.DESCRIPTION or 'sẽ' in live.DESCRIPTION
    assert 'validation/return/mean' in live.DESCRIPTION
    assert 'test/return/mean' in live.DESCRIPTION
    assert 'trống' in live.DESCRIPTION
    assert 'gpu_eval_periodic/mean_return' in live.DESCRIPTION
    view=live.build()
    assert len(view.sections)==1
    assert isinstance(view.sections[0].panels[0],wr.MarkdownPanel)
    assert 'EVAL' not in live.COLUMNS[3] # progress is not eval


def test_only_creates_new_saved_view_no_write_to_running_run():
    src=inspect.getsource(live)
    assert 'resume=' not in src
    assert 'wandb.init(' not in src
    assert 'r.summary.update(' not in src
    assert 'run.summary[' not in src
    assert 'nwuser' in src
    assert 'View.from_url' not in src
