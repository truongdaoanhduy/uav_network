"""Compatibility entrypoints must preserve terminal telemetry and mutable state."""
import pytest
import torch
from baselines_clean.unified_e2e_train_eval_2xt4 import SyntheticNeighbor82Env
from baselines_clean.fast_train_eval_2xt4 import WarpOneHopZeroSyncAdapter


@pytest.mark.parametrize('auto_reset', [False, True])
def test_synthetic_reports_post_step_alive_before_reset(auto_reset):
    env = SyntheticNeighbor82Env(1, obs_dim=91, cont_dim=5, horizon=3)
    env.reset(seed=44)
    env._battery.fill_(1e-9)
    _, _, term, _, _, info = env.step(torch.zeros((1, 6, 5)),
        torch.zeros((1, 6), dtype=torch.uint8), auto_reset=auto_reset)
    assert term.tolist() == [1]
    assert info['alive_count'].tolist() == [0.0]


def test_legacy_adapter_does_not_create_inference_state():
    with torch.inference_mode():
        env = WarpOneHopZeroSyncAdapter(1, device='cpu', horizon=4, learned_ack_power_v392=True)
    for key in ('_prev_retry', 'prior_hello', 'prior_data', 'prior_ack'):
        assert not getattr(env, key).is_inference(), key
    env.reset(seed=44)
    info = env.step(torch.zeros((1, 6, 5)),
        torch.zeros((1, 6), dtype=torch.uint8), auto_reset=False)[-1]
    assert 'battery_delta_j' in info and 'retirement_writeoff_j' in info
