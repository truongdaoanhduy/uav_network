"""P2 V410-D1-05 / D2-01: masked-out UAV lanes never leak uninitialized memory."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu import zhang_obstacle3_v332 as mod


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_new_masked_obstacle_scratch_is_initialized_even_when_allocator_is_poisoned(monkeypatch, device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA not available")
    wp.init()
    n = 2
    positions = wp.zeros((n, 6, 3), dtype=wp.float32, device=device)
    battery = wp.ones((n, 6), dtype=wp.float32, device=device)
    builds = wp.from_numpy(np.array([[800, 800, 20, -20]] * n, dtype=np.float32), dtype=wp.float32, device=device)
    world = SimpleNamespace(
        envs=n, device=device, params=SimpleNamespace(
            num_buildings=1, rectangular_buildings=True, fov_radius_m=50.0,
            neighbor82_v377=True),
        buffers={"positions": positions, "battery": battery},
        build_wp=builds, b_stride=1,
        _launch=lambda kernel, dim, inputs: wp.launch(kernel, dim=dim, inputs=inputs, device=device),
    )
    mask = wp.from_numpy(np.array([1, 0], dtype=np.uint8), dtype=wp.uint8, device=device)
    old_empty = wp.empty

    def poison_alloc(shape, dtype, device):
        if tuple(shape) == (2, 6, 30) and dtype == wp.float32:
            return wp.full(shape, float("nan"), dtype=dtype, device=device)
        return old_empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(wp, "empty", poison_alloc)
    result = mod.obstacle3_from_world_v332(world, learner_device=device, only_mask_u8=mask)
    assert torch.isfinite(result).all(), "Masked-out row read uninitialized scratch"
    # Neighbor82 missing-obstacle sentinel is (1,1,1), including untouched lanes.
    assert torch.equal(result[1], torch.ones_like(result[1]))
