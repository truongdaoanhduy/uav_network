"""V276 pack-order regression: never starve newer own-origin evidence when >62 dirty.

Uses the *actual* Warp packet injection kernel, on CPU and CUDA.  The
canonical V275 mode sets enable_data_mule=False; legacy data-mule remains
unmodified to avoid silently modifying an unrelated MDP.
"""
from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("dirty", [40, 62, 63, 80])
def test_active_v276_selects_latest_k_without_changing_small_packets(device, dirty):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA not available")
    n = WarpCompressedRadioNetworkV67(
        1, num_uavs=6, grid_w=20, device=device,
        enable_data_mule=False, enable_peer=False,
    )
    gen = n.data["ledger_gen"].numpy()
    gen[0, 0, 0, :dirty] = np.arange(1, dirty + 1, dtype=np.int16)
    wp.copy(n.data["ledger_gen"], wp.array(gen, dtype=wp.int16, device=device))
    pos = n.data["ledger_pos"].numpy()
    pos[0, 0, 0, :dirty] = np.uint16(2)
    wp.copy(n.data["ledger_pos"], wp.array(pos, dtype=wp.uint16, device=device))

    dst = np.full((1, 6), -1, dtype=np.int32)
    dst[0, 0] = 6
    wp.launch(
        inject_v67, dim=(1, 6),
        inputs=[n.state, n.dims, wp.array(dst, dtype=wp.int32, device=device)],
        device=device,
    )
    k = int(n.data["pending_entries"].numpy()[0, 0, 5])
    words = n.data["pending_word0"].numpy()[0, 0, 5, :k]
    ids = ((words >> 3) & 0x1FF).astype(int).tolist()
    expected = list(range(max(0, dirty - 62), dirty))
    assert sorted(ids) == expected, (device, dirty, ids)
    assert k == min(dirty, 62)
    assert int(n.data["pending_valid"].numpy()[0, 0, 5]) == 1
    if dirty <= 62:
        assert ids == expected, "Small packet must retain V275 original byte order"


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_tied_generation_has_deterministic_cid_priority(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA not available")
    n = WarpCompressedRadioNetworkV67(
        1, num_uavs=6, grid_w=20, device=device,
        enable_data_mule=False, enable_peer=False,
    )
    gen = n.data["ledger_gen"].numpy()
    gen[0, 0, 0, :80] = np.int16(100)
    wp.copy(n.data["ledger_gen"], wp.array(gen, dtype=wp.int16, device=device))
    dst = np.full((1, 6), -1, dtype=np.int32)
    dst[0, 0] = 6
    wp.launch(inject_v67, dim=(1, 6),
              inputs=[n.state, n.dims, wp.array(dst, dtype=wp.int32, device=device)],
              device=device)
    words = n.data["pending_word0"].numpy()[0, 0, 5, :62]
    ids = ((words >> 3) & 0x1FF).astype(int)
    np.testing.assert_array_equal(ids, np.arange(62))

@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("seed", [12, 44, 99])
def test_newest_k_matches_cpu_reference_for_400_random_cells(device, seed):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA not available")
    n = WarpCompressedRadioNetworkV67(
        1, num_uavs=6, grid_w=20, device=device,
        enable_data_mule=False, enable_peer=False,
    )
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 2000, size=400, dtype=np.int16)
    gen = n.data["ledger_gen"].numpy()
    gen[0, 0, 0, :] = arr
    wp.copy(n.data["ledger_gen"], wp.array(gen, dtype=wp.int16, device=device))
    dst = np.full((1, 6), -1, dtype=np.int32)
    dst[0, 0] = 6
    wp.launch(inject_v67, dim=(1, 6),
              inputs=[n.state, n.dims, wp.array(dst, dtype=wp.int32, device=device)],
              device=device)
    words = n.data["pending_word0"].numpy()[0, 0, 5, :62]
    ids = ((words >> 3) & 0x1FF).astype(int).tolist()
    expected = sorted(range(400), key=lambda cid: (-int(arr[cid]), cid))[:62]
    assert sorted(ids) == sorted(expected)
