"""Rejected steps cannot repeat geometry violations from the previous tick."""
import numpy as np
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.zhang_no_shield_v284 import _zhang_penalty_v284


def test_blocked_step_clears_stale_geometry_counts_without_changing_reward():
    w = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    b = w.buffers
    b['step_blocked'].fill_(1)
    b['zhang_violations'].fill_(7)
    b['reward'].fill_(-123.0)
    wp.launch(_zhang_penalty_v284, 1, inputs=[
        b['positions'], b['battery'], w.build_wp, len(w.buildings), int(w.b_stride),
        float(w.params.uav_safe_distance_m), b['reward'], b['reward_components'],
        b['safety_reason'], b['zhang_violations'], b['step_blocked'], 30.0, 2.0,
    ], device='cpu')
    np.testing.assert_array_equal(b['zhang_violations'].numpy(), 0)
    np.testing.assert_array_equal(b['reward'].numpy(), -123.0)


def test_selective_reset_already_clears_only_selected_violation_rows():
    w = make_one_hop_world_v365(envs=2, hello_frame_bytes=82, neighbor82_v377=True)
    w.buffers['zhang_violations'].fill_(7)
    w.reset(np.asarray([True, False]))
    np.testing.assert_array_equal(w.buffers['zhang_violations'].numpy(), [[0, 0, 0], [7, 7, 7]])
