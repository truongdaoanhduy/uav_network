"""V367 CUDA cold-start regression: keep the huge MAC warmup separate.

This is an architectural contract; it does not claim GPU parity.
"""
from __future__ import annotations

from zhang_xue.gpu.kernels.mission_v79_reset_obs import (
    _finalize_reset_v79,
    _observe_core_v79,
    _reset_world_v79,
    step_v67_masked,
)


def test_masked_mac_warmup_isolated_from_reset_and_obs_compilation():
    # A single kernel delegates to the full V67 MAC event loop; compiling its
    # dependencies with every mission reset/observation kernel is unnecessary.
    assert step_v67_masked.module is not _reset_world_v79.module
    assert step_v67_masked.module is not _observe_core_v79.module
    assert _reset_world_v79.module is _finalize_reset_v79.module
    assert step_v67_masked.module.options['enable_backward'] is False
