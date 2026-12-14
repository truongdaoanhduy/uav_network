"""Rejected transitions pay once; stepping an already-done lane pays zero."""
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('failure', ['invalid_xy', 'mac_overflow'])
def test_rejection_penalty_survives_reward_dispatch_once(device, failure):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('CUDA required')
    w = make_one_hop_world_v365(envs=2, horizon=10, seed=44,
        neighbor82_v377=True, hello_frame_bytes=82, device=device)
    xy = torch.zeros((2, 6, 2), device=device)
    if failure == 'invalid_xy':
        xy[0, 0, 0] = float('nan')
    else:
        wp.to_torch(w.network.data['overflow'])[0] = 1
    dst = torch.zeros((2, 6), dtype=torch.int32, device=device)
    power = torch.full((2, 6), .1, device=device)
    def step():
        w.step_radio_power(wp.from_torch(xy), wp.from_torch(dst),
            power, power, ack_power_w=power, strict=False)
    step()
    assert int(w.buffers['done'].numpy()[0]) == 1
    assert float(w.buffers['reward'].numpy()[0]) == -w.params.safety_failure_penalty
    assert float(w.buffers['reward_components'].numpy()[0, 4]) == -w.params.safety_failure_penalty
    assert int(w.buffers['episode_step'].numpy()[0]) == 0
    assert int(w.buffers['termination_reason'].numpy()[0]) == (1 if failure == 'invalid_xy' else 16)
    position = w.buffers['positions'].numpy()[0].copy()
    step()
    assert float(w.buffers['reward'].numpy()[0]) == 0.
    np.testing.assert_array_equal(position, w.buffers['positions'].numpy()[0])
