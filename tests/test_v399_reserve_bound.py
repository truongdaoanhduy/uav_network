"""Tight steady-flight reserve still bounds all accepted speeds and PA streams."""
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.mobility.rotary_energy import (
    steady_full_step_reserve_j, zeng_propulsion_power_w,
)
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter


@pytest.mark.parametrize('vmax', [0.0, 10.0, 40.0])
def test_steady_reserve_uses_maximum_of_complete_power_curve(vmax):
    bound = steady_full_step_reserve_j(vmax, 1.0, 0.1, radio_power_w=9.0)
    expected = max(zeng_propulsion_power_w(0.0), zeng_propulsion_power_w(vmax)) + 15.0 + 9.0
    assert bound == pytest.approx(expected, abs=1e-10)
    for speed in np.linspace(0.0, vmax, 401):
        assert zeng_propulsion_power_w(speed) + 15.0 + 9.0 <= bound + 1e-10


def test_preflight_does_not_retire_uavs_that_can_fund_the_true_worst_step():
    env = WarpOneHopZeroSyncAdapter(1, device='cpu', horizon=8, learned_ack_power_v392=True)
    env.world.buffers['battery'].fill_(750.0)
    env.world.buffers['battery_comp'].zero_()
    info = env.step(torch.zeros((1, 6, 5)), torch.zeros((1, 6), dtype=torch.uint8),
                    auto_reset=False)[-1]
    assert info['alive_count'].tolist() == [6.0]
    assert info['retirement_writeoff_j'].tolist() == [0.0]
    assert (wp.to_torch(env.world.buffers['battery']) > 0).all()
