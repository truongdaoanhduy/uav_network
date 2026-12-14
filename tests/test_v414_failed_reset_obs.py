"""An unsuccessful selective reset must never publish previous-episode observations."""
from dataclasses import replace
import numpy as np
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def test_failed_reset_invalidates_previous_episode_obs_and_action_masks():
    w = make_one_hop_world_v365(envs=2, device='cpu', seed=44,
        neighbor82_v377=True, hello_frame_bytes=82)
    w.buffers['obs'].fill_(77.)
    w.buffers['mask'].fill_(1)
    w._v365_hop_mask.fill_(1)
    sibling = w.buffers['obs'].numpy()[1].copy()
    w.params = replace(w.params, max_events=1)
    w.reset(done=np.array([1, 0], dtype=np.uint8))
    assert int(w.buffers['failed'].numpy()[0]) == 1
    assert not np.any(w.buffers['obs'].numpy()[0] == 77.)
    assert not np.any(w.buffers['mask'].numpy()[0])
    hops = w._v365_hop_mask.numpy()[0]
    assert np.all(hops[:, 0] == 1)
    assert not np.any(hops[:, 1:])
    np.testing.assert_array_equal(w.buffers['obs'].numpy()[1], sibling)
