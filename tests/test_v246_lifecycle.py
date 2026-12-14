"""V246 lifecycle contracts on Warp CPU, CUDA eager and CUDA Graph."""
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.gpu.kernels.random_scene_v230 import reset_random_scene_v230

CFG = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs/scenario_v242_energy220k_candidate.yaml"
DEVICES = ["cpu", "cuda:0"]


def make_world(device):
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("no CUDA")
    return WarpParallelMissionV80(GPUWorldV80Params.from_yaml(CFG, envs=2, device=device, seed=44))


def drive(world, actions, graph=False, discrete=None):
    a = wp.array(actions, dtype=wp.float32, device=world.device)
    radio = np.zeros((2, 6), np.int32) if discrete is None else discrete
    d = wp.array(radio, dtype=wp.int32, device=world.device)
    if graph:
        with wp.ScopedCapture(device=world.device) as cap:
            world.step(a, d)
        wp.capture_launch(cap.graph)
    else:
        world.step(a, d)


def save_lane(world, lane=0):
    state = {"network:dest": world.network._dest_buf.numpy()[lane].copy()}
    for prefix, buffers in (("network", world.network.data), ("world", world.buffers)):
        for k, a in buffers.items():
            if k in {"step_blocked", "post_step_blocked", "warmup_mask"}:
                continue
            if a.ndim and a.shape[0] == 2:
                state[prefix + ":" + k] = a.numpy()[lane].copy()
    return state


def assert_unchanged(world, before):
    after = save_lane(world)
    for key in before:
        np.testing.assert_array_equal(after[key], before[key], err_msg=key)


@pytest.mark.parametrize("device,graph", [("cpu", False), ("cuda:0", False), ("cuda:0", True)])
@pytest.mark.parametrize("invalid", [False, True])
def test_normal_terminal_lane_is_noop_until_reset(device, graph, invalid):
    world = make_world(device)
    actions = np.zeros((2, 6, 2), np.float32)
    drive(world, actions)  # compile and exercise normal path before graph capture
    ticks = world.buffers["episode_step"]
    steps = ticks.numpy()
    steps[0] = world.params.horizon - 1
    wp.copy(ticks, wp.array(steps, dtype=wp.int32, device=device))
    drive(world, actions)
    assert world.buffers["truncated"].numpy().tolist() == [1, 0]
    assert world.buffers["failed"].numpy().tolist() == [0, 0]
    before = save_lane(world)
    peer_clock = world.network.data["now"].numpy()[1]
    if invalid:
        actions[0, 0, 0] = np.nan
    drive(world, actions, graph)
    assert world.buffers["failed"].numpy()[0] == 0
    assert_unchanged(world, before)
    assert world.network.data["now"].numpy()[1] == peer_clock + 1_000_000
    world.reset(np.array([True, False]))
    assert world.buffers["done"].numpy()[0] == 0




@wp.kernel
def inject_bad_reset_geometry(geometry_error: wp.array(dtype=wp.uint8)):
    geometry_error[0] = wp.uint8(1)
