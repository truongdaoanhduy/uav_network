"""Verify V424/V425 horizon=200 (dt=1.0s) and battery_drain_enabled=False contract."""
from pathlib import Path
import torch
import warp as wp
from scripts.presets.selected_v424 import SelectedBaselineV424
from baselines_clean.runtime_v424 import make_world_v424, close_world_v424

ROOT = Path(__file__).resolve().parents[1]


def test_selected_v424_yaml_has_horizon_100_and_battery_drain_disabled():
    cfg = SelectedBaselineV424.load(ROOT / 'configs/baselines/selected_v424.yaml')
    assert cfg.horizon == 200
    assert cfg.test_episodes == 4000
    assert cfg.battery_drain_enabled is False
    assert cfg.e_max_j == 220000.0


def test_v424_world_battery_does_not_drain_when_disabled():
    env = make_world_v424(
        num_envs=2, horizon=200, device='cpu', seed=44,
        e_max_j=220000.0, battery_drain_enabled=False,
    )
    try:
        assert env.world.params.horizon == 200
        assert env.world.params.dt_s == 1.0
        assert env._scenario_rule_v424.contract['battery_drain_enabled'] is False
        env.reset(seed=44)
        cont = torch.ones((2, 6, 5), dtype=torch.float32)
        disc = torch.zeros((2, 6), dtype=torch.int64)
        for _ in range(10):
            _, _, _, _, _, info = env.step(cont, disc, auto_reset=True)
            assert torch.all(info['energy_j'] == 0.0)
            assert torch.all(info['battery_delta_j'] == 0.0)
            assert torch.all(info['alive_count'] == 6.0)
        batt = wp.to_torch(env.world.buffers['battery'])
        comp = wp.to_torch(env.world.buffers['battery_comp'])
        assert torch.all(batt == 220000.0)
        assert torch.all(comp == 0.0)
    finally:
        close_world_v424(env)


def test_v424_world_battery_drains_when_explicitly_enabled():
    env = make_world_v424(
        num_envs=1, horizon=200, device='cpu', seed=44,
        e_max_j=220000.0, battery_drain_enabled=True,
    )
    try:
        assert env._scenario_rule_v424.contract['battery_drain_enabled'] is True
        env.reset(seed=44)
        cont = torch.ones((1, 6, 5), dtype=torch.float32)
        disc = torch.zeros((1, 6), dtype=torch.int64)
        _, _, _, _, _, info = env.step(cont, disc, auto_reset=True)
        batt = wp.to_torch(env.world.buffers['battery'])
        assert torch.all(batt < 220000.0)
        assert float(info['battery_delta_j'].sum()) > 0.0
    finally:
        close_world_v424(env)

def test_actor_cohorts_allows_test4000():
    from scripts.eval_pool4000.actor_layout_v425 import actor_cohorts
    states, eps = actor_cohorts([{'w': 1}], size=4000, episodes=4000, smoke=False)
    assert len(states) == 1 and eps == 4000
