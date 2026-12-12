"""D4-11: decoded HELLO cache lifetime starts when reception completes."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import ROUTE_TTL_US
from zhang_xue.gpu.kernels.routing_v312 import v312_inject_decoded_hello_test
from zhang_xue.gpu.kernels.mission_v89_hello_peer import observe_hello_peers_v89
from scripts.gpu.one_hop_world_v365 import mask_one_hop_v365


def network():
    n = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, device='cpu',
        routing_profile='neighbor82', neighbor82_v377=True, enable_peer_telemetry=True)
    n.data['hello_active_at_us'].numpy()[0, 1] = 80
    n.data['hello_active_pose'].numpy()[0, 1, :] = [.9, .1, 0., 0.]
    n.data['hello_dv_seq'].numpy()[0, 1, 1] = 21
    n.data['now'].fill_(100)
    wp.launch(v312_inject_decoded_hello_test, dim=1, inputs=[n.state, n.dims, 0, 1], device='cpu')
    return n


@pytest.mark.parametrize('offset,expected_present', [(0, 1), (19, 1), (20, 0)])
def test_neighbor82_cache_and_route_share_rx_expiry(offset, expected_present):
    n = network()
    # At TX+TTL the route remains valid for the 20 us receive duration.
    now = 80 + int(ROUTE_TTL_US) + offset
    n.data['now'].fill_(now)
    pos = wp.zeros((1, 2, 2), dtype=wp.float32, device='cpu')
    vel = wp.zeros_like(pos)
    obs = wp.zeros((1, 2, 549), dtype=wp.float32, device='cpu')
    wp.launch(observe_hello_peers_v89, dim=(1, 2),
        inputs=[n.state, pos, vel, obs, 15.], device='cpu')
    actual_present = float(obs.numpy()[0, 0, 518])
    assert actual_present == expected_present
    assert int(n.data['route_expiry'].numpy()[0, 0, 1]) == 100 + int(ROUTE_TTL_US)
    assert (now < int(n.data['route_expiry'].numpy()[0, 0, 1])) == bool(expected_present)
    assert int(n.data['hello_rx_at_us'].numpy()[0, 0, 1]) == 100
    n.data['dirty_dest'].numpy()[0, 0, 1] = 1
    mission = wp.ones((1, 2, 3), dtype=wp.uint8, device='cpu')
    mask = wp.zeros((1, 2, 8), dtype=wp.uint8, device='cpu')
    wp.launch(mask_one_hop_v365, dim=(1, 2), inputs=[n.state, n.dims, mission, mask], device='cpu')
    assert int(mask.numpy()[0, 0, 2]) == expected_present
    if not expected_present:
        # A later route advertisement cannot revive stale decoded telemetry.
        n.data['route_expiry'].numpy()[0, 0, 1] = now + 1000
        wp.launch(mask_one_hop_v365, dim=(1, 2), inputs=[n.state, n.dims, mission, mask], device='cpu')
        assert int(mask.numpy()[0, 0, 2]) == 0


@pytest.mark.parametrize('new_seq', [20, 21, (21 + 32768) % 65536])
def test_rejected_hello_preserves_rx_cache_and_route_lifetime(new_seq):
    n = network()
    timestamp = n.data['hello_rx_at_us'].numpy().copy()
    pose = n.data['hello_rx_pose'].numpy().copy()
    expiry = n.data['route_expiry'].numpy().copy()
    n.data['now'].fill_(110)
    n.data['hello_dv_seq'].numpy()[0, 1, 1] = new_seq
    n.data['hello_active_at_us'].numpy()[0, 1] = 105
    n.data['hello_active_pose'].numpy()[0, 1, :] = .7
    wp.launch(v312_inject_decoded_hello_test, dim=1, inputs=[n.state, n.dims, 0, 1], device='cpu')
    np.testing.assert_array_equal(n.data['hello_rx_at_us'].numpy(), timestamp)
    np.testing.assert_array_equal(n.data['hello_rx_pose'].numpy(), pose)
    np.testing.assert_array_equal(n.data['route_expiry'].numpy(), expiry)
