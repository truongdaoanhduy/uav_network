"""Positive-coverage observations after a prefix with undefined coverage."""
import json
import pytest
import torch
from tests.test_v387_x2_c03_checkpoint_counts import fakeworld
from scripts.gpu.one_hop_episode_metrics_v383 import new_episode_state,capture_completed_episodes,episode_summary

@pytest.mark.parametrize('prefix',[0,1,9,33])
def test_first_coverage_sample_uses_only_defined_observations(prefix,tmp_path):
    state=new_episode_state(1)
    for _ in range(prefix):capture_completed_episodes(fakeworld([0]),torch.zeros(1),state)
    # Round-trip the actual metrics checkpoint payload, including no-target runs.
    p=tmp_path/'state.json';p.write_text(json.dumps(state));state=json.loads(p.read_text())
    w=fakeworld([2]);w.buffers['gcs_tp'].a[0,0]=1
    capture_completed_episodes(w,torch.zeros(1),state)
    assert state['counts']['target_coverage']==1
    assert episode_summary(state)['mean_target_coverage']==pytest.approx(.5)
    assert state['counts']['length_steps']==prefix+1


def test_mixed_terminal_worlds_have_separate_metric_denominators():
    state=new_episode_state(2);w=fakeworld([0,2]);w.buffers['gcs_tp'].a[1,0]=1
    capture_completed_episodes(w,torch.zeros(2),state)
    assert state['counts']['target_coverage']==1
    assert episode_summary(state)['mean_target_coverage']==.5
    assert episode_summary(state)['mean_length_steps']==1.
