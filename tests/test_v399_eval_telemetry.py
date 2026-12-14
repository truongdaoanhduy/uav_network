"""Evaluation retains retirement/OOB counters and real completion masks."""
import numpy as np
import pytest
import torch
import warp as wp
from baselines_clean.unified_e2e_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter, evaluate_vectorized,
)
from scripts.gpu import one_hop_metrics_v387 as metrics


class Silent:
    def act(self, obs, explore=False):
        return torch.zeros((*obs.shape[:2], 5)), torch.zeros(obs.shape[:2], dtype=torch.uint8)


@pytest.mark.parametrize('eval_horizon,completed', [(2, False), (8, True)])
def test_eval_passes_actual_completion_mask_to_matured_pdr(monkeypatch, eval_horizon, completed):
    env = WarpOneHopZeroSyncAdapter(1, device='cpu', horizon=8, learned_ack_power_v392=True)
    original = metrics.accumulate_neighbor82_completed_v387
    seen = []
    def record(network, mask):
        seen.append(np.asarray(mask).copy())
        return original(network, mask)
    monkeypatch.setattr(metrics, 'accumulate_neighbor82_completed_v387', record)
    evaluate_vectorized(Silent(), env, horizon=eval_horizon, seed=44)
    assert seen[0].tolist() == [completed]


class RetiringAdapter(WarpOneHopZeroSyncAdapter):
    def reset(self, seed=None):
        result = super().reset(seed=seed)
        battery = wp.to_torch(self.world.buffers['battery'])
        battery[0, 0] = 64.0
        wp.to_torch(self.world.buffers['positions'])[0, 1, 0] = 1100.0
        return result


def test_eval_keeps_retirement_battery_delta_and_separate_oob_metrics():
    env = RetiringAdapter(1, device='cpu', horizon=8, learned_ack_power_v392=True)
    result = evaluate_vectorized(Silent(), env, horizon=2, seed=44)
    assert result['eval_retirement_writeoff_j_mean'] >= 63.99
    assert result['eval_oob_rate'] == 1.0
    # The first tick completes this failed episode. Frozen terminal state
    # must not count again on the second evaluation tick.
    assert result['eval_oob_steps_mean'] == 1.0
    assert result['eval_collision_steps_mean'] == 0.0
    assert result['eval_battery_delta_j_mean'] >= result['eval_energy_mean']
    assert result['eval_energy_scope'] == 'flight_plus_radio_excluding_retirement_writeoff_j_before_PDR_drain'
