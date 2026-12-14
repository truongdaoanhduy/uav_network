"""Five teammate slots exclude the seventh radio (GCS)."""
import numpy as np
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.kernels.mission_v89_hello_peer import (
    observe_hello_peers_v89, observe_hello_peers_v89_unfailed)


@pytest.mark.parametrize('blocked_variant', [False, True])
def test_gcs_hello_does_not_occupy_uav_peer_slot(blocked_variant):
    w = make_one_hop_world_v365(envs=1, device='cpu', seed=44,
        neighbor82_v377=True, hello_frame_bytes=82)
    n = w.network.data
    n['hello_rx_at_us'].fill_(-1)
    # Only GCS is known: no teammate slot may become present.
    ts = n['hello_rx_at_us'].numpy().copy()
    ts[0, 0, 6] = int(n['now'].numpy()[0])
    wp.copy(n['hello_rx_at_us'], wp.array(ts, dtype=wp.int32, device='cpu'))
    obs = wp.zeros((1, 6, 549), dtype=wp.float32, device='cpu')
    args = [w.network.state, w.buffers['positions'], w.buffers['velocities'], obs, 40.]
    if blocked_variant:
        args.append(wp.zeros(1, dtype=wp.uint8, device='cpu'))
    wp.launch(observe_hello_peers_v89_unfailed if blocked_variant else observe_hello_peers_v89,
        (1, 6), args, device='cpu')
    peers = obs.numpy()[0, 0, 514:].reshape(5, 7)
    np.testing.assert_array_equal(peers[:, 4], np.zeros(5))
