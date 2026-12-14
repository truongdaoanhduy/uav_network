"""CUDA aliases denote the same actual device for sliced MAC budgets."""
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_event_budget_accepts_canonical_warp_device_for_alias(device):
    if device == 'cuda' and not wp.is_cuda_available():
        pytest.skip('CUDA required')
    n = WarpCompressedRadioNetworkV67(1, num_uavs=1, grid_w=2,
        device=device, routing_profile='neighbor82', neighbor82_v377=True,
        enable_peer_telemetry=True)
    baseline = wp.zeros(1, dtype=wp.int32, device=wp.get_device(device))
    mask = wp.zeros(1, dtype=wp.uint8, device=device)
    n.step(duration_us=10, max_events=10000, failed=mask,
        event_budget_baseline=baseline, check_host_guards=False)
    assert int(n.data['overflow'].numpy()[0]) == 0
