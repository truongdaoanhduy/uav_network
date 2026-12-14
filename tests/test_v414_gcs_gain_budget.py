"""Unlatching a target must not replenish its finite information-gain budget."""
from dataclasses import replace
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387


@pytest.mark.parametrize('asymmetric', [False, True])
def test_unlatch_replay_cannot_earn_same_gcs_information_twice(asymmetric):
    w = make_one_hop_world_v365(envs=1, device='cpu', seed=44,
        neighbor82_v377=True, hello_frame_bytes=82)
    w.params = replace(w.params, enable_tp_unlatch=True)
    if asymmetric:
        w.logme = w.logmf * .9
    b, n = w.buffers, w.network.data
    c = int(torch.nonzero(wp.to_torch(b['truth'])[0])[0])
    total = 0.
    minimum = 1.
    for tick, (count, live) in enumerate([(1, 0), (2, 1), (0, 0), (1, 0), (2, 1)] * 3, 1):
        wp.to_torch(b['episode_step'])[0] = tick
        wp.to_torch(b['gcs_tp_active'])[0, c] = live
        wp.to_torch(b['gcs_tp'])[0, c] = 1 if tick >= 2 else 0
        wp.to_torch(n['ledger_gen'])[0, 6, 0, c] = tick if count else -1
        wp.to_torch(n['ledger_pos'])[0, 6, 0, c] = count
        total += float(gcs_information_gain_v387(w, freeze_confirmed_targets_v401=True)[0])
        current = float(b['gcs_min_u_v387'].numpy()[0, c])
        assert current <= minimum + 1e-7
        minimum = current
    assert total <= 1. + 1e-6
