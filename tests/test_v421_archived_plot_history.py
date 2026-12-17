"""Reproduce compressed-only W&B histories using real journal compression."""
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
import torch
from baselines_clean.compressed_journal_v420 import compact_journal
from baselines_clean.journal_v420 import append_records
from scripts.v419_wandb_three_sections import local_phase_data

def archived_training(root):
    p=root/'training_diagnostics.jsonl'
    point={'Training/vector_step':1,'Training/episode_return':7.}
    append_records(p,[dict(step=1,point=point)])
    compact_journal(p,force=True)
    p.unlink()
    return point

def test_plot_reader_prefers_archived_diagnostics_over_missing_live_tail(tmp_path):
    expected=archived_training(tmp_path)
    actual=local_phase_data(tmp_path,phase='training')
    assert actual['training']==[expected]

def test_eval_plot_reader_accepts_archived_only_validation_journal(tmp_path):
    from tests.test_v419_wandb_three_sections import _fixture_run
    root=_fixture_run(tmp_path)
    p=root/'deferred_val100_test1000/validation_snapshots.jsonl'
    compact_journal(p,force=True);p.unlink()
    got=local_phase_data(root,phase='evaluation')
    assert len(got['evaluation'])==2

def test_training_hook_replays_archived_history_into_reporter(tmp_path,monkeypatch):
    from baselines_clean.v419_wandb_training_hook import V419WandbTrainingHook
    from tests.test_v419_wandb_three_sections import _Wandb
    expected=archived_training(tmp_path)
    fake=_Wandb();monkeypatch.setitem(sys.modules,'wandb',fake)
    args=SimpleNamespace(checkpoint_dir=tmp_path,wandb_online=True,wandb_project='test',
        wandb_entity=None,algo='matd3',wandb_mode='offline')
    hook=V419WandbTrainingHook(args,seed=44,start_step=1,device=torch.device('cpu'))
    try:assert fake.runs[0].rows==[{**expected,'env_step':1024}]
    finally:hook.close()
