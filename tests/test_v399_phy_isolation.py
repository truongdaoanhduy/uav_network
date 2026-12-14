"""PHY wrappers keep failed worlds frozen and standalone MAC blackout current."""
from dataclasses import replace
import numpy as np
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67


def test_update_phy_preserves_rf_position_scratch_for_blocked_sibling():
    w = make_one_hop_world_v365(envs=2, hello_frame_bytes=82, neighbor82_v377=True)
    w.buffers['rf_positions'].fill_(77.0)
    mask = wp.array(np.array([1, 0], dtype=np.uint8), device='cpu')
    w._update_phy(mask)
    rf = w.buffers['rf_positions'].numpy()
    np.testing.assert_array_equal(rf[0], 77.0)
    assert not np.all(rf[1] == 77.0)


def test_neighbor82_defaults_to_frozen_phy_and_versions_optional_dynamic():
    w = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    assert w.params.source_dynamic_phy_v330 is False
    # V411 introduced the separate sampled-PHY experiment. The production
    # default stays frozen; it is no longer an unsupported dataclass value.
    optional = replace(w.params, source_dynamic_phy_v330=True)
    optional.validate()
    assert optional.dynamic_phy_slices_v411 in (10, 20, 50, 100)


@pytest.mark.parametrize('shape,radius,xy', [
    ('manhattan', 1, (275.0, 275.0)),
    ('circle', 1, (310.0, 310.0)),
    ('circle_m', 50, (310.0, 310.0)),
])
def test_standalone_phy_updates_both_gain_and_mac_blackout(shape, radius, xy):
    n = WarpCompressedRadioNetworkV67(1, num_uavs=1, grid_w=20, device='cpu',
        routing_profile='neighbor82', neighbor82_v377=True, enable_peer_telemetry=True)
    pos = np.array([[[*xy, 100.0], [800.0, 800.0, 0.0]]], dtype=np.float32)
    n.update_phy_from_positions(pos, [], [(5, 5)], radius, 50.0, blackout_shape=shape)
    assert n.data['radio_in_blackout_v396'].numpy()[0].tolist() == [1, 0]
    assert n.data['gain'].numpy()[0, 0, 1] == 0.0


def test_standalone_phy_strides_isolate_blackout_geometry_per_world():
    n = WarpCompressedRadioNetworkV67(2, num_uavs=1, grid_w=20, device='cpu',
        routing_profile='neighbor82', neighbor82_v377=True, enable_peer_telemetry=True)
    pos = np.array([[[275.0, 275.0, 100.0], [800.0, 800.0, 0.0]]] * 2, dtype=np.float32)
    n.update_phy_from_positions(pos, [], [(5, 5), (10, 10)], 1, 50.0,
                                blackout_shape='circle', bo_stride=1)
    assert n.data['radio_in_blackout_v396'].numpy()[:, 0].tolist() == [1, 0]
