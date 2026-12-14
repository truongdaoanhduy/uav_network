"""A first masked refresh uses the published Neighbor82 missing-obstacle sentinel."""
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_first_masked_obstacle_refresh_pads_unselected_lane_with_ones(device):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('CUDA required')
    w = make_one_hop_world_v365(envs=2, seed=44, device=device,
        neighbor82_v377=True, hello_frame_bytes=82)
    mask = wp.from_torch(torch.tensor([1, 0], dtype=torch.uint8, device=device))
    out = obstacle3_from_world_v332(w, learner_device=device, only_mask_u8=mask)
    assert torch.equal(out[1], torch.ones_like(out[1]))
    assert torch.isfinite(out).all()
