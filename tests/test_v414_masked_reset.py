"""Reset replaces both lock flags for selected lanes only."""
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_selective_reset_clears_both_locks_and_preserves_sibling(device):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('CUDA required')
    w = make_one_hop_world_v365(envs=2, device=device, seed=44,
        neighbor82_v377=True, hello_frame_bytes=82)
    for key in ['step_blocked', 'post_step_blocked']:
        w.buffers[key].fill_(1)
    before = w.buffers['positions'].numpy()[1].copy()
    w.reset(done=np.array([1, 0], dtype=np.uint8))
    for key in ['step_blocked', 'post_step_blocked']:
        np.testing.assert_array_equal(w.buffers[key].numpy(), [0, 1])
    np.testing.assert_array_equal(w.buffers['positions'].numpy()[1], before)
    assert np.isfinite(w.buffers['obs'].numpy()[0]).all()


def test_reset_failure_keeps_selected_lane_locked():
    from dataclasses import replace
    w = make_one_hop_world_v365(envs=2, device='cpu', seed=44,
        neighbor82_v377=True, hello_frame_bytes=82)
    w.params = replace(w.params, max_events=1)
    w.reset(done=np.array([1, 0], dtype=np.uint8))
    assert int(w.buffers['failed'].numpy()[0]) == 1
    assert int(w.buffers['step_blocked'].numpy()[0]) == 1
    assert int(w.buffers['post_step_blocked'].numpy()[0]) == 1
