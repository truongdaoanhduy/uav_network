"""Non-strict RF value rejection is atomic and leaves prior-done lanes alone."""
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


@pytest.mark.parametrize('neighbor82', [False, True])
def test_bad_rf_cannot_commit_and_cannot_mutate_done_lane(neighbor82):
    w = make_one_hop_world_v365(envs=2, device='cpu', seed=44,
        neighbor82_v377=neighbor82, hello_frame_bytes=82 if neighbor82 else 90)
    wp.to_torch(w.buffers['done'])[1] = 1
    before = {k: w.network.data[k].numpy().copy() for k in
              ['hello_power_setting', 'data_power_setting', 'overflow']}
    xy = wp.zeros((2, 6, 2), dtype=wp.float32, device='cpu')
    dst = wp.zeros((2, 6), dtype=wp.int32, device='cpu')
    hp = torch.full((2, 6), .1)
    dp = hp.clone()
    hp[:, 0] = float('nan')
    dp[:, 1] = -99.
    w.step_radio_power(xy, dst, hp, dp, strict=False)
    assert int(w.network.data['overflow'].numpy()[0]) != 0
    for k in ['hello_power_setting', 'data_power_setting']:
        np.testing.assert_array_equal(w.network.data[k].numpy(), before[k])
    assert int(w.network.data['overflow'].numpy()[1]) == int(before['overflow'][1])
