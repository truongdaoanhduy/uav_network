"""Bounded V316 launch uses exactly the unmodified per-world SimPy-derived state machine."""
from __future__ import annotations
import numpy as np
import pytest
from zhang_xue.gpu.kernels.events_v316_chunk import step_v316_masked_chunk
from zhang_xue.gpu.kernels.mission_v79_reset_obs import step_v67_masked
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import wp

@pytest.mark.parametrize("duration_us", [1000, 6000])
def test_chunked_masked_kernel_matches_original_for_every_network_array(duration_us):
    nets = [
        WarpCompressedRadioNetworkV67(
            num_envs=3, num_uavs=2, grid_w=2,
            device="cpu", routing_profile="dsdv",
        )
        for _ in range(2)
    ]
    original, chunked = nets
    assert original.data.keys() == chunked.data.keys()
    # Identical starting memory including queues, DSDV metadata and RNG.
    for k in original.data:
        wp.copy(chunked.data[k], original.data[k])
    active = wp.array(np.array([1, 0, 1], dtype=np.uint8), dtype=wp.uint8, device="cpu")
    event_budget_start = wp.array(chunked.data["event_count"].numpy(),
                                 dtype=wp.int32, device="cpu")
    phys = (duration_us, 100, 0.1, 1e-11, 4e-13, 4.0)
    wp.launch(step_v67_masked, dim=3,
              inputs=[original.state, original.dims, active, *phys], device="cpu")
    for offset, count in ((0, 2), (2, 1)):
        wp.launch(step_v316_masked_chunk, dim=count,
                  # The raw reference kernel does not clear billed accumulators.
                  # Both launches share the pre-step event budget snapshot.
                  inputs=[chunked.state, chunked.dims, active, *phys, offset,
                          0, event_budget_start], device="cpu")
    mismatched = [
        key for key in original.data
        if not np.array_equal(original.data[key].numpy(),
                              chunked.data[key].numpy(), equal_nan=True)
    ]
    assert not mismatched, "Network arrays differed: "+repr(mismatched)
