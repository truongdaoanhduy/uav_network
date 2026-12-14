"""Moving PHY exports the committed endpoint and stops overflowing lanes."""
from dataclasses import replace
import numpy as np
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def make_world():
    return make_one_hop_world_v365(envs=2, device='cpu', seed=44,
        neighbor82_v377=True, hello_frame_bytes=82,
        source_dynamic_phy_v411=True, dynamic_phy_slices_v411=10)


def test_dynamic_phy_public_pose_matches_committed_endpoint():
    w = make_world()
    xy = wp.full((2, 6, 2), .5, dtype=wp.float32, device='cpu')
    dst = wp.zeros((2, 6), dtype=wp.int32, device='cpu')
    w.step(xy, dst)
    np.testing.assert_allclose(w.buffers['rf_positions'].numpy()[:, :6, :2],
        w.buffers['positions'].numpy()[:, :6, :2], atol=1e-5, rtol=0.)


def test_dynamic_phy_overflow_stops_further_pose_predictions():
    w = make_world()
    w.params = replace(w.params, max_events=1)
    before = w.buffers['positions'].numpy().copy()
    trace = []
    original_step = w.network.step
    def traced_step(*args, **kwargs):
        result = original_step(*args, **kwargs)
        trace.append((w.network.data['overflow'].numpy().copy(),
                      w.buffers['rf_positions'].numpy().copy()))
        return result
    w.network.step = traced_step
    xy = wp.full((2, 6, 2), .5, dtype=wp.float32, device='cpu')
    dst = wp.zeros((2, 6), dtype=wp.int32, device='cpu')
    w.step(xy, dst)
    assert np.all(w.network.data['overflow'].numpy() != 0)
    for e in range(2):
        first = next(i for i, (overflow, _) in enumerate(trace) if overflow[e])
        assert first < len(trace) - 1, 'Fixture must leave at least one later slice'
        for _, pose in trace[first + 1:]:
            np.testing.assert_array_equal(pose[e], trace[first][1][e])
    np.testing.assert_array_equal(w.buffers['positions'].numpy(), before)
