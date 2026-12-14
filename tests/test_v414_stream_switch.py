"""Switching Torch streams must order the previous adapter operation."""
import pytest
import torch
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_adapter_switch_waits_on_previous_actual_torch_stream():
    a = WarpOneHopZeroSyncAdapter(num_envs=1, device='cuda:0')
    a.reset()
    torch.cuda.synchronize()
    first = torch.cuda.Stream()
    second = torch.cuda.Stream()
    battery = a.wp.to_torch(a.world.buffers['battery'])
    with torch.cuda.stream(first), a._warp_scope():
        torch.cuda._sleep(100_000_000)
        battery.fill_(12345.)
    with torch.cuda.stream(second), a._warp_scope():
        observed = battery.clone()
    second.synchronize()
    try:
        assert torch.all(observed == 12345.), observed.cpu()
    finally:
        first.synchronize()
