"""A confirmed static target cannot mint r1 after live confirmation expires."""
from dataclasses import replace
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288


def test_strict_c3_completed_target_retains_its_cognitive_reward_budget():
    w = make_one_hop_world_v365(envs=1, device='cpu', seed=44,
        neighbor82_v377=True, hello_frame_bytes=82, c3_gates_cognition_v401=True)
    w.params = replace(w.params, enable_tp_unlatch=True)
    b, n = w.buffers, w.network.data
    c = int(torch.nonzero(wp.to_torch(b['truth'])[0])[0])
    total = 0.
    # (evidence count, live TP before reward, sticky TP now)
    timeline = [(1, 0, 0), (2, 1, 1), (0, 1, 1), (1, 0, 1), (2, 1, 1)] * 3
    for tick, (count, live, sticky) in enumerate(timeline, 1):
        wp.to_torch(b['episode_step'])[0] = tick
        wp.to_torch(b['gcs_tp_active'])[0, c] = live
        # Sticky confirmation remains set once first established.
        wp.to_torch(b['gcs_tp'])[0, c] = int(sticky or tick > 2)
        wp.to_torch(n['ledger_gen'])[0, 6, 0, c] = tick if count else -1
        wp.to_torch(n['ledger_pos'])[0, 6, 0, c] = count
        apply_zhang_reward_v288(w)
        total += float(b['v288_cognitive_bonus'].numpy()[0])
    assert total <= 30. + 1e-5, total
