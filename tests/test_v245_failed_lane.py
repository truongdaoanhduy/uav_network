from pathlib import Path

import numpy as np
import pytest

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.gpu.state_v67 import wp

CFG = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs/scenario_v242_energy220k_candidate.yaml"


@pytest.mark.parametrize("device,graph", [("cpu", False), ("cuda:0", False), ("cuda:0", True)])
@pytest.mark.parametrize("fault", ["nan", "invalid_radio"])
def test_failed_lane_isolated_and_resettable(device, graph, fault):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    params = GPUWorldV80Params.from_yaml(CFG, envs=2, device=device, seed=44)
    world = WarpParallelMissionV80(params)
    reference = WarpParallelMissionV80(params)
    actions = np.zeros((2, 6, 2), np.float32)
    radio = np.ones((2, 6), np.int32)
    valid_act = wp.array(actions, dtype=wp.float32, device=device)
    valid_radio = wp.array(radio, dtype=wp.int32, device=device)
    if fault == "nan":
        actions[0, 0, 0] = np.nan
    else:
        radio[0, 0] = 3
    bad_act = wp.array(actions, dtype=wp.float32, device=device)
    bad_radio = wp.array(radio, dtype=wp.int32, device=device)
    # Warm module paths before capture, then reset to identical seeded start.
    if graph:
        world.step(valid_act, valid_radio)
        reference.step(valid_act, valid_radio)
    names = tuple(k for k, a in world.network.data.items() if a.ndim and a.shape[0] == 2)
    before = world.network.snapshot(names)
    before_steps = world.buffers["episode_step"].numpy().copy()
    before_positions = world.buffers["positions"].numpy().copy()
    if graph:
        with wp.ScopedCapture(device=device) as capture:
            world.step(bad_act, bad_radio)
        wp.capture_launch(capture.graph)
    else:
        world.step(bad_act, bad_radio)
    reference.step(valid_act, valid_radio)
    actual = world.network.snapshot(names)
    expected = reference.network.snapshot(names)
    assert world.buffers["failed"].numpy().tolist() == [1, 0]
    assert world.buffers["safety_reason"].numpy()[0] & 16
    assert world.buffers["reward"].numpy()[0] == -100.0
    assert world.buffers["done"].numpy()[0] == 1
    assert actual["now"][0] == before["now"][0], "invalid lane advanced network clock"
    assert world.buffers["episode_step"].numpy()[0] == before_steps[0]
    np.testing.assert_array_equal(world.buffers["positions"].numpy()[0], before_positions[0])
    assert actual["now"][1] == before["now"][1] + 1_000_000
    for name in names:
        np.testing.assert_array_equal(actual[name][0], before[name][0], err_msg=name)
        np.testing.assert_array_equal(actual[name][1], expected[name][1], err_msg=name)
    world.step(valid_act, valid_radio)
    assert world.buffers["safety_reason"].numpy()[0] & 16
    assert world.network.data["now"].numpy()[0] == before["now"][0]
    world.reset(np.array([True, False]))
    assert world.buffers["failed"].numpy()[0] == 0
    clock = world.network.data["now"].numpy()[0]
    world.step(valid_act, valid_radio)
    assert world.network.data["now"].numpy()[0] == clock + 1_000_000



@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_other_lane_selective_reset_preserves_failed_state(device):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    world = WarpParallelMissionV80(GPUWorldV80Params.from_yaml(CFG, envs=2, device=device, seed=44))
    actions = np.full((2, 6, 2), 0.1, np.float32)
    radio = wp.zeros((2, 6), dtype=wp.int32, device=device)
    world.step(wp.array(actions, dtype=wp.float32, device=device), radio)
    actions[0, 0, 0] = np.nan
    world.step(wp.array(actions, dtype=wp.float32, device=device), radio)
    names = tuple(k for k, a in world.network.data.items() if a.ndim and a.shape[0] == 2)
    frozen = world.network.snapshot(names)
    done = world.buffers["done"].numpy().copy()
    assert done.tolist() == [1, 0]
    # Reset world 1 but leave the terminal world 0 untouched.
    world.reset(np.array([False, True]))
    np.testing.assert_array_equal(world.buffers["done"].numpy(), done)
    assert world.buffers["safety_reason"].numpy()[0] & 16
    after = world.network.snapshot(names)
    for name in names:
        np.testing.assert_array_equal(after[name][0], frozen[name][0], err_msg=name)



@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_optional_disk_penalty_only_excludes_invalid_action(device):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    from zhang_xue.gpu.kernels.mission_v80_shield import _v215_post_reward_disk_excess

    actions = np.ones((2, 6, 2), np.float32)
    actions[1, 0, 0] = np.nan
    action = wp.array(actions, dtype=wp.float32, device=device)
    # Current D1-11 penalty excludes retired agents via the battery input.
    battery = wp.array(np.ones((2, 6), np.float32), dtype=wp.float32, device=device)
    rewards = wp.array(np.array([-100.0, -100.0], np.float32), dtype=wp.float32, device=device)
    components = wp.zeros((2, 8), dtype=wp.float32, device=device)
    residual = wp.zeros(2, dtype=wp.float32, device=device)
    flags = wp.array(np.array([2, 16], np.uint8), dtype=wp.uint8, device=device)
    wp.launch(_v215_post_reward_disk_excess, 2, [action, battery, rewards, components, residual, 0.5, 0, flags], device=device)
    assert residual.numpy()[0] > 0
    assert rewards.numpy()[0] < -100
    assert residual.numpy()[1] == 0
    assert rewards.numpy()[1] == -100
