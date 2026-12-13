"""V411 regression: observe actual PHY gain snapshots during one Neighbor82 tick."""
import numpy as np
import warp as wp

from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def test_100ms_neighbor82_channel_gain_refreshes_during_motion_cpu():
    world = make_one_hop_world_v365(
        envs=1, seed=44, device="cpu", horizon=3, neighbor82_v377=True,
        hello_frame_bytes=82, learned_ack_power_v392=True,
        source_dynamic_phy_v411=True, dynamic_phy_slices_v411=10,
    )
    gain_snapshots, time_snapshots = [], []
    original_step = world.network.step

    def traced_step(*args, **kwargs):
        time_snapshots.append(int(world.network.data["now"].numpy()[0]))
        gain_snapshots.append(world.network.data["gain"].numpy().copy())
        return original_step(*args, **kwargs)

    world.network.step = traced_step
    actions = wp.array(np.full((1, 6, 2), 0.8, dtype=np.float32), dtype=wp.float32, device="cpu")
    destinations = wp.zeros((1, 6), dtype=wp.int32, device="cpu")
    world.step(actions, destinations)

    assert len(time_snapshots) == 10, time_snapshots
    assert np.array_equal(np.diff(time_snapshots), np.full(9, 100_000)), time_snapshots
    n_changed = sum(
        not np.array_equal(gain_snapshots[i - 1], gain_snapshots[i])
        for i in range(1, 10)
    )
    assert n_changed > 0, "PHY must change within the 1 s MAC interval"
    assert (world.network.data["overflow"].numpy() == 0).all()
    assert int(world.network.data["now"].numpy()[0]) == time_snapshots[0] + 1_000_000
