"""Hard boundary keeps pre-clamp attempted violations visible to reward."""
import pytest
import warp as wp
from baselines_clean.runtime_v424 import make_world_v424, close_world_v424
from zhang_xue.gpu.zhang_wall_motion_v400 import _move_nominal_force_accel_v400
from zhang_xue.gpu.zhang_no_shield_v284 import _zhang_penalty_v284


def move(world, xy, velocity):
    b = world.buffers
    b['battery'].fill_(200000.)
    b['battery_comp'].zero_()
    b['failed'].zero_()
    b['step_blocked'].zero_()
    b['post_step_blocked'].zero_()
    b['velocities'].zero_()
    b['candidates'].zero_()
    wp.to_torch(b['positions'])[0, 0, :2] = wp.to_torch(wp.array([xy], dtype=wp.float32))[0]
    for axis, v in enumerate(velocity):
        wp.to_torch(b['candidates'])[0, 0, axis] = v
    b['battery_pre_motion_v384'].fill_(200000.)
    world._launch(_move_nominal_force_accel_v400, world.envs, [
        b['positions'], b['velocities'], b['candidates'], b['v_safe'],
        b['pos_xy'], b['pos_prev_xy'], b['battery'], b['battery_comp'],
        world.network.state, b['failed'], b['unsafe_mask'], b['intervention'],
        b['step_blocked'], 1., world.params.zhang_padding_margin_m, 0., 8.])


def penalty(world):
    b = world.buffers
    b['reward'].zero_()
    b['reward_components'].zero_()
    b['safety_reason'].zero_()
    world._launch(_zhang_penalty_v284, world.envs, [
        b['positions'], b['battery_pre_motion_v384'], world.build_wp, 0, 0,
        0., b['reward'], b['reward_components'], b['safety_reason'],
        b['zhang_violations'], b['post_step_blocked'], 30., 20.])
    return b['zhang_violations'].numpy()[0, 2], b['reward'].numpy()[0]


@pytest.mark.parametrize('xy,velocity,expected', [
    ((995., 500.), (8., 3.), (1000., 503.)),
    ((5., 500.), (-8., 3.), (0., 503.)),
    ((999., 999.), (8., 8.), (1000., 1000.)),
])
def test_attempt_is_penalized_once_per_uav_before_position_is_clamped(xy, velocity, expected):
    env = make_world_v424(num_envs=1, horizon=4, device='cpu', seed=44)
    try:
        move(env.world, xy, velocity)
        actual = env.world.buffers['positions'].numpy()[0, 0, :2]
        assert tuple(actual) == pytest.approx(expected)
        count, reward = penalty(env.world)
        assert count == 1
        assert reward == pytest.approx(-20.)
        assert env.world.buffers['safety_reason'].numpy()[0] & 1
    finally:
        close_world_v424(env)


def test_inward_motion_and_tangential_velocity_are_preserved():
    env = make_world_v424(num_envs=1, horizon=4, device='cpu', seed=44)
    try:
        move(env.world, (1000., 500.), (-8., 3.))
        b = env.world.buffers
        assert tuple(b['positions'].numpy()[0, 0, :2]) == pytest.approx((992., 503.))
        assert tuple(b['velocities'].numpy()[0, 0, :2]) == pytest.approx((-8., 3.))
        assert penalty(env.world) == (0, 0.)
    finally:
        close_world_v424(env)
