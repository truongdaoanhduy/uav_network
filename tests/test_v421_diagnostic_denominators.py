"""Episode outcomes and all-dead AoI have different valid sample populations."""
from types import SimpleNamespace

import pytest
import torch

from baselines_clean.v419_wandb_training_hook import V419WandbTrainingHook


def hook(tmp_path):
    return V419WandbTrainingHook(SimpleNamespace(wandb_online=False, checkpoint_dir=tmp_path),
        seed=44, start_step=0, device=torch.device('cpu'))


@pytest.mark.parametrize('reason', ['unsafe', 'battery_empty', 'success', 'horizon', 'mac_overflow'])
def test_terminal_reason_fraction_counts_completed_episodes(tmp_path, reason):
    h = hook(tmp_path)
    key = 'terminal_' + reason
    rollout = SimpleNamespace(terminal_mask=torch.zeros(2, dtype=torch.bool))
    values = {key: torch.zeros(2)}
    rollout.step_values = lambda info: values
    h.rollout = rollout
    for _ in range(199):h.observe({})
    rollout.terminal_mask[0] = True
    values[key][0] = 1.
    h.observe({})
    result = h.finish_window(torch.stack(h.extra_tensors()).tolist())
    assert result[key] == 1., 'one episode ended with this reason; rate must be 100%'


def test_aoi_excludes_worlds_with_no_living_uavs(tmp_path):
    h = hook(tmp_path)
    values = {'env_aoi': torch.tensor([10., 0.]), 'env_alive_count': torch.tensor([6., 0.])}
    h.rollout = SimpleNamespace(terminal_mask=torch.zeros(2, dtype=torch.bool), step_values=lambda info: values)
    h.observe({'aoi_valid_uavs': torch.tensor([6, 0])})
    result = h.finish_window(torch.stack(h.extra_tensors()).tolist())
    assert result['env_aoi'] == 10.


def test_no_episode_or_living_uav_reports_no_fabricated_rate(tmp_path):
    h = hook(tmp_path)
    values = {'terminal_success': torch.zeros(2), 'env_aoi': torch.zeros(2),
              'env_alive_count': torch.zeros(2)}
    h.rollout = SimpleNamespace(terminal_mask=torch.zeros(2, dtype=torch.bool), step_values=lambda info: values)
    h.observe({'aoi_valid_uavs': torch.zeros(2)})
    result = h.finish_window(torch.stack(h.extra_tensors()).tolist())
    assert 'terminal_success' not in result and 'env_aoi' not in result
