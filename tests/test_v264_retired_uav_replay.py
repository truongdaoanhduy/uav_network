"""V264 energy-retirement must not be misreported as a shield motion edit."""
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from scripts.gpu.replay_v84 import store_transitions
from uav_network.algorithms.core.action_types import Action


class _CaptureReplay:
    def __init__(self):
        self.rows = []

    def add_batch(self, *fields):
        self.rows.append(fields)


def _world(battery):
    wp.init()
    nominal = torch.zeros(1, 6, 2, dtype=torch.float32)
    nominal[0, 0, 0] = 5.
    return SimpleNamespace(buffers={
        "candidates": wp.from_torch(nominal),
        "v_safe": wp.from_torch(torch.zeros_like(nominal)),
        "battery": wp.from_torch(torch.tensor([battery], dtype=torch.float32)),
        "failed": wp.from_torch(torch.zeros(1, dtype=torch.uint8)),
        "intervention": wp.from_torch(torch.zeros(1)),
    })


@pytest.mark.parametrize("mode", ["raw", "raw_penalized", "dual"])
def test_energy_retirement_is_not_penalized_as_geometric_shield_intervention(mode):
    old = torch.zeros(1, 6, 553)
    old[..., 9] = 1.0  # Alive in the prior observation before energy preflight.
    replay = _CaptureReplay()
    action = Action(torch.zeros(1, 6, 2), torch.zeros(1, 6, dtype=torch.int64))
    rew = torch.tensor([4.])
    world = _world([0., 50., 50., 50., 50., 50.])  # UAV 0 retired before motor step.
    details = store_transitions(
        replay, old, torch.zeros(1, 6), action, rew, old, torch.zeros(1, 6),
        torch.zeros(1), world,
        SimpleNamespace(v_max_mps=15.0, w_blocked_motion=0.0, energy_full_step_preflight=True),
        "cpu", mode, 1.0, return_details=True,
    )
    assert float(details["shield_cost"][0]) == 0.0
    assert float(details["training_reward"][0]) == pytest.approx(4.0)
    assert details["extra_rows"] == 0


def test_live_uav_keeps_real_shield_correction_cost():
    old = torch.zeros(1, 6, 553)
    old[..., 9] = 1.0
    replay = _CaptureReplay()
    action = Action(torch.zeros(1, 6, 2), torch.zeros(1, 6, dtype=torch.int64))
    details = store_transitions(
        replay, old, torch.zeros(1, 6), action, torch.tensor([4.]),
        old, torch.zeros(1, 6), torch.zeros(1),
        _world([50., 50., 50., 50., 50., 50.]),
        SimpleNamespace(v_max_mps=15.0, w_blocked_motion=0.0, energy_full_step_preflight=True),
        "cpu", "raw_penalized", 1.0, return_details=True,
    )
    assert float(details["shield_cost"][0]) == pytest.approx((5. / 15.)**2, abs=1e-6)


def test_legacy_without_preflight_keeps_real_motion_cost_on_terminal_depletion():
    old=torch.zeros(1,6,553)
    old[...,9]=1.0
    action=Action(torch.zeros(1,6,2),torch.zeros(1,6,dtype=torch.int64))
    details=store_transitions(
        _CaptureReplay(),old,torch.zeros(1,6),action,torch.tensor([4.]),
        old,torch.zeros(1,6),torch.zeros(1),
        _world([0.,50.,50.,50.,50.,50.]),
        SimpleNamespace(v_max_mps=15.,w_blocked_motion=0.,energy_full_step_preflight=False),
        "cpu","raw_penalized",1.,return_details=True,
    )
    assert float(details["shield_cost"][0])==pytest.approx(1./9.,abs=1e-6)



def test_v254_full_step_reserve_strictly_exceeds_actual_energy_debit():
    # This strict margin justifies interpreting battery=0 after a successful
    # preflight-enabled step as pre-motion retirement, not post-motion depletion.
    import numpy as np
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.mobility.rotary_energy import steady_full_step_reserve_j, uav_step_energy_j
    cfg=load_scenario(
        "research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml"
    )
    assert cfg.energy_full_step_preflight
    reserve=steady_full_step_reserve_j(cfg.v_max_mps,cfg.dt_s,cfg.tx_power_w)
    actual_max=max(
        uav_step_energy_j(float(v),cfg.dt_s,dt_s=cfg.dt_s,tx_power_w=cfg.tx_power_w)
        for v in np.linspace(0.,cfg.v_max_mps,1001)
    )
    assert reserve - actual_max > 30.0, (reserve,actual_max)
