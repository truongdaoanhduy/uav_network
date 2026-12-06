"""Regression for the V251 one-offer-per-source-per-second cohort audit limit.

This test documents incompatibility; it does NOT fix it or authorize
treating cohort PDR for W>1 as valid. pdr_invalid fails closed.
"""
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_multiple_same_source_offers_in_one_second_invalidate_old_pdr_bucket(device):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    net = WarpCompressedRadioNetworkV67(
        1, num_uavs=2, grid_w=2, q_cap=8, k_entries=1,
        window_per_destination=2, enable_data_mule=False, device=device,
    )
    s = net.data
    net.dims.enable_pdr_audit = 1
    wp.to_torch(s["now"])[0] = 1_000_000
    wp.to_torch(s["ledger_gen"])[0, 0, 0, 0] = 7
    wp.to_torch(s["ledger_gen"])[0, 0, 0, 1] = 8
    dst = wp.array(np.array([[2, -1]], dtype=np.int32), dtype=wp.int32, device=device)
    for _ in range(2):
        wp.launch(inject_v67, dim=(1, 2), inputs=[net.state, net.dims, dst], device=device)
    assert int(s["q_count"].numpy()[0, 0]) == 2
    assert int(s["pdr_gcs_offered"].numpy()[0]) == 2
    assert int(s["pdr_invalid"].numpy()[0, 0]) == 1, (
        "Legacy one-per-second cohort PDR must be invalid rather than silently misleading"
    )
