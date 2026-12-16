import json
import pytest
from baselines_clean.v419_fig10_metrics import TrainingFig10Metrics


def test_resume_discards_only_the_torn_tail_before_truncating_future_windows(tmp_path):
    first=TrainingFig10Metrics(envs=1,device='cpu',log_interval=2,output_dir=tmp_path,seed=44)
    state=first.state_dict()
    path=tmp_path/'fig10_training_windows.jsonl'
    path.write_bytes(json.dumps({'train_outer_step_end':2}).encode()+b'\n{"train_outer_step_end":')
    restored=TrainingFig10Metrics(envs=1,device='cpu',log_interval=2,output_dir=tmp_path,
        seed=44,start_step=0,restored_state=state)
    assert not path.exists() or not path.read_bytes().strip()
    assert restored.total_episodes==0


def test_resume_does_not_hide_corrupt_interior_journal_rows(tmp_path):
    first=TrainingFig10Metrics(envs=1,device='cpu',log_interval=2,output_dir=tmp_path,seed=44)
    path=tmp_path/'fig10_training_windows.jsonl'
    path.write_text('broken interior\n'+json.dumps({'train_outer_step_end':2})+'\n')
    with pytest.raises(ValueError):
        TrainingFig10Metrics(envs=1,device='cpu',log_interval=2,output_dir=tmp_path,
            seed=44,start_step=0,restored_state=first.state_dict())
