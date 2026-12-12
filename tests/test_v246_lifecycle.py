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


def assert_unchanged(world, before, *, expected_changes=None):
    after = save_lane(world)
    expected_changes = {} if expected_changes is None else expected_changes
    assert expected_changes.keys() <= before.keys()
    for key in before:
        expected = expected_changes.get(key, before[key])
        np.testing.assert_array_equal(after[key], expected, err_msg=key)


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


@pytest.mark.parametrize("device", DEVICES)
def test_first_physical_disk_penalty_applies_once(device, monkeypatch):
    monkeypatch.setenv("UAV_V215_DISK_PENALTY_WEIGHT", "0.5")
    world = make_world(device)
    pos = world.buffers["positions"]
    values = pos.numpy()
    values[0, 1, :] = values[0, 0, :]
    wp.copy(pos, wp.array(values, dtype=wp.float32, device=device))
    actions = np.ones((2, 6, 2), np.float32)
    drive(world, actions)
    assert world.buffers["done"].numpy()[0] == 1
    assert world.buffers["failed"].numpy()[0] == 1
    assert int(world.buffers["safety_reason"].numpy()[0]) & 16 == 0
    assert world.buffers["v215_disk_penalty"].numpy()[0] > 0
    before = save_lane(world)
    drive(world, actions)
    # D1-11 clears telemetry on a blocked step; physical state remains frozen.
    cleared = {"world:v215_disk_penalty": np.zeros_like(before["world:v215_disk_penalty"])}
    assert_unchanged(world, before, expected_changes=cleared)
    actions[0, 0, 0] = np.nan
    drive(world, actions)
    assert_unchanged(world, before, expected_changes=cleared)


@wp.kernel
def inject_bad_reset_geometry(geometry_error: wp.array(dtype=wp.uint8)):
    geometry_error[0] = wp.uint8(1)


@pytest.mark.parametrize("device,graph", [("cpu", False), ("cuda:0", False), ("cuda:0", True)])
def test_bad_selected_reset_has_no_warmup(device, graph, monkeypatch):
    world = make_world(device)
    reference = make_world(device)
    actions = np.zeros((2, 6, 2), np.float32)
    if graph:
        drive(world, actions)  # Compile only; both worlds will reset below.
        drive(reference, actions)
    launch = world._launch

    def with_fault(kernel, dim, inputs):
        launch(kernel, dim, inputs)
        if kernel is reset_random_scene_v230:
            launch(inject_bad_reset_geometry, 1, [world.buffers["geometry_error"]])

    monkeypatch.setattr(world, "_launch", with_fault)
    world.reset(np.array([True, True]))
    assert world.buffers["failed"].numpy().tolist() == [1, 0]
    assert world.network.data["now"].numpy().tolist() == [0, 600_000]
    assert world.network.data["event_count"].numpy()[0] == 0
    assert world.buffers["done"].numpy().tolist() == [1, 0]
    assert world.buffers["terminated"].numpy().tolist() == [1, 0]
    assert world.buffers["reward"].numpy()[0] == -100
    assert world.buffers["safety_reason"].numpy()[0] & 64
    reference.reset(np.array([True, True]))
    before = save_lane(world)
    peer_clock = world.network.data["now"].numpy()[1]
    for invalid in (False, True):
        actions[0, 0, 0] = np.nan if invalid else 0.0
        drive(world, actions, graph)
        drive(reference, np.zeros_like(actions))
        # D2-10 resolves a failed lane to no destination, clearing stale scratch.
        cleared = {"network:dest": np.full_like(before["network:dest"], -1)}
        assert_unchanged(world, before, expected_changes=cleared)
        expected_peer = save_lane(reference, 1)
        actual_peer = save_lane(world, 1)
        for key, expected in expected_peer.items():
            np.testing.assert_array_equal(actual_peer[key], expected, err_msg=key)
        peer_clock += 1_000_000
        assert world.network.data["now"].numpy()[1] == peer_clock
    monkeypatch.setattr(world, "_launch", launch)
    world.reset(np.array([True, False]))
    assert world.buffers["done"].numpy()[0] == 0
    assert world.network.data["now"].numpy()[0] == 600_000


@pytest.mark.parametrize("device,graph", [("cpu", False), ("cuda:0", False), ("cuda:0", True)])
@pytest.mark.parametrize("fault", ["nan", "invalid_discrete"])
def test_invalid_action_never_inherits_last_shield_diagnostics(device, graph, fault):
    world = make_world(device)
    actions = np.random.default_rng(44).uniform(-1, 1, size=(2, 6, 2)).astype(np.float32)
    drive(world, actions)
    assert world.buffers["done"].numpy().tolist() == [0, 0]
    # For seed 44 real shield intervention is nonzero on the preceding step.
    assert world.buffers["intervention"].numpy()[0] > 0.0
    # A naturally open lane never has a nonzero physical unsafe mask; inject
    # a diagnostic sentinel solely to check the reset contract at this edge.
    unsafe = world.buffers["unsafe_mask"]
    sentinels = unsafe.numpy()
    sentinels[0, 2] = 1
    wp.copy(unsafe, wp.array(sentinels, dtype=wp.uint8, device=device))
    before = save_lane(world)
    dis = np.zeros((2, 6), np.int32)
    if fault == "nan":
        actions[0, 0, 0] = np.nan
    else:
        dis[0, 0] = 3
    drive(world, actions, graph, dis)
    assert world.buffers["safety_reason"].numpy()[0] == 16
    assert world.buffers["reward"].numpy()[0] == -100.0
    assert world.buffers["done"].numpy()[0] == 1
    assert world.buffers["intervention"].numpy()[0] == 0.0
    assert not world.buffers["unsafe_mask"].numpy()[0].any()
    after = save_lane(world)
    diagnostic_or_outcome = {
        "failed", "safety_reason", "reward", "reward_components", "terminated",
        "truncated", "done", "termination_reason", "v215_disk_penalty",
        "intervention", "unsafe_mask",
    }
    for key, value in before.items():
        if key.startswith("network:") or key.split(":", 1)[1] not in diagnostic_or_outcome:
            np.testing.assert_array_equal(after[key], value, err_msg=key)
    drive(world, np.zeros_like(actions))
    assert_unchanged(world, after)
