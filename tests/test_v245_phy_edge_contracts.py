"""V245 PHY schema boundaries, without changing the modeled radio."""
import numpy as np
import pytest

from zhang_xue.gpu.runtime_v67 import normalize_phy_inputs


def _normalize(buildings=(), blackout_centers=()):
    positions = np.zeros((1, 7, 3), dtype=np.float32)
    return normalize_phy_inputs(positions, buildings, blackout_centers, envs=1, radios=7)


@pytest.mark.parametrize("shape", [(4,), (2, 2), (0, 3), (1, 1, 4)])
def test_rejects_buildings_with_wrong_rank_or_columns(shape):
    values = np.broadcast_to([1.0, 2.0, 3.0, 4.0], (1, 4)).ravel()
    if np.prod(shape) == 0:
        values = values[:0]
    with pytest.raises(ValueError, match=r"buildings.*\(N,4\)"):
        _normalize(buildings=values.reshape(shape))


@pytest.mark.parametrize("shape", [(0, 3), (0, 1), (3, 0), (1, 0, 2)])
def test_rejects_empty_blackout_arrays_with_wrong_schema(shape):
    with pytest.raises(ValueError, match=r"blackout centers.*\(M,2\)"):
        _normalize(blackout_centers=np.empty(shape))


@pytest.mark.parametrize("inputs", [((), ()), (np.empty((0, 4)), np.empty((0, 2)))])
def test_preserves_empty_geometry_accepted_by_existing_callers(inputs):
    _, buildings, blackout_centers = _normalize(*inputs)
    assert buildings.shape == (0, 4)
    assert buildings.dtype == np.float32
    assert blackout_centers.shape == (0, 2)
    assert blackout_centers.dtype == np.int32


def test_preserves_cylinder_rectangle_and_integer_centers():
    buildings = [[20, 25, 5, 70], [30, 35, 6, -7]]
    blackout_centers = [[1, 2], [3, 4]]
    _, b, c = _normalize(buildings, blackout_centers)
    np.testing.assert_array_equal(b, buildings)
    np.testing.assert_array_equal(c, blackout_centers)
