"""Transaction boundaries in V80 step() and selected-lane reset."""
from pathlib import Path

import numpy as np
import pytest

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.gpu.state_v67 import wp

CFG = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs/scenario_v242_energy220k_candidate.yaml"


def _world(device):
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return WarpParallelMissionV80(GPUWorldV80Params.from_yaml(CFG, envs=2, device=device, seed=44))


def _actions(device):
    a = np.broadcast_to(np.array([0.5, 0.0], np.float32), (2, 6, 2)).copy()
    d = np.ones((2, 6), np.int32)
    return wp.array(a, dtype=wp.float32, device=device), wp.array(d, dtype=wp.int32, device=device)


def _snapshot(world):
    return {f"{group}.{key}": value.numpy().copy()
            for group, values in (("mission", world.buffers), ("network", world.network.data))
            for key, value in values.items() if hasattr(value, "numpy")}


@pytest.mark.parametrize("options", [
    {"UAV_V215_DISK_MODE": "bad"},
    {"UAV_V215_DISK_PENALTY_WEIGHT": "bad"},
    {"UAV_V215_DISK_PENALTY_WEIGHT": "NaN"},
    {"UAV_V215_DISK_PENALTY_SQUARED": "bad"},
    {"UAV_V218_ACCEL_MODE": "bad"},
    {"UAV_V215_DISK_MODE": "1", "UAV_V218_ACCEL_MODE": "1"},
])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_invalid_host_options_raise_before_any_mutation(monkeypatch, options, device):
    world = _world(device)
    before = _snapshot(world)
    for key, value in options.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        world.step(*_actions(device))
    after = _snapshot(world)
    for name, expected in before.items():
        np.testing.assert_array_equal(after[name], expected, err_msg=name)


@pytest.mark.parametrize("mode", ["automatic", "selective"])
@pytest.mark.parametrize("device,graph", [("cpu",False),("cuda:0",False),("cuda:0",True)])
def test_reset_does_not_republish_hello_offer_for_unselected_moving_lane(mode, device, graph):
    world = _world(device)
    world.step(*_actions(device))
    before = _snapshot(world)
    assert world.buffers["done"].numpy().tolist() == [0, 0]
    assert not np.array_equal(before["network.hello_offer_pose"][0, :6, :2], world.buffers["positions"].numpy()[0, :6, :2])
    if mode == "selective":
        tick = wp.array([0, 1], dtype=wp.uint8, device=device)
    def reset():
        if mode == "selective":
            world._reset_with_device_mask(tick)
        else:
            world.auto_reset_gpu()
    if graph:
        with wp.ScopedCapture(device=device) as cap:
            reset()
        wp.capture_launch(cap.graph)
    else:
        reset()
    after = _snapshot(world)
    for name, expected in before.items():
        if (name in {"mission.step_blocked", "mission.post_step_blocked", "mission.warmup_mask"}
                or not expected.ndim or expected.shape[0] != 2):
            continue
        np.testing.assert_array_equal(after[name][0], expected[0], err_msg=name)
    if mode == "selective":
        assert after["mission.episode_id"][1] == before["mission.episode_id"][1] + 1
