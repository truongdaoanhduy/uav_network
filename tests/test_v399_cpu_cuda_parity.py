"""Seed-44 multi-step parity, including terminal next_obs and selective reset."""
import numpy as np
import pytest
import torch
import warp as wp
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter


def rollout(device):
    env = WarpOneHopZeroSyncAdapter(2, device=device, seed=44, horizon=12,
        learned_ack_power_v392=True, strict_host_checks=False)
    env.reset(seed=44)
    records = []
    for step in range(16):
        action = torch.zeros((2, 6, 5), device=device)
        action[..., 0] = 0.1
        action[..., 1] = -0.05
        action[..., 2] = -1.0
        action[..., 3] = 1.0
        action[..., 4] = 0.25
        dest = torch.full((2, 6), 7, dtype=torch.uint8, device=device)
        obs, reward, term, trunc, done, info = env.step(action, dest, auto_reset=True)
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        assert not info['overflow'].any()
        row = {k: v.detach().cpu().numpy().copy() for k, v in {
            'obs': obs, 'reward': reward, 'done': done,
            'terminated': term, 'truncated': trunc,
            'energy_j': info['energy_j'], 'battery_delta_j': info['battery_delta_j'],
            'collision': info['collision'], 'out_of_bounds': info['out_of_bounds'],
            'gcs_offered': info['gcs_offered'], 'gcs_received': info['gcs_received'],
            'reset_obs': info['reset_obs'],
        }.items()}
        for name in ('positions', 'battery', 'truth', 'episode_id', 'episode_step'):
            row[name] = env.world.buffers[name].numpy().copy()
        records.append(row)
    return records


def test_seed44_cpu_multi_step_and_terminal_reset_control():
    rows = rollout('cpu')
    assert rows[11]['done'].tolist() == [1, 1]
    assert rows[11]['episode_step'].tolist() == [0, 0]
    assert rows[12]['done'].tolist() == [0, 0]
    assert np.any(rows[11]['obs'] != rows[11]['reset_obs'])
    assert sum(float(r['gcs_offered'].sum()) for r in rows) > 0.0


@pytest.mark.skipif(not (torch.cuda.is_available() and wp.is_cuda_available()),
                    reason='Physical NVIDIA GPU required for CPU-CUDA parity')
def test_seed44_cpu_cuda_multi_step_phy_mac_energy_reward_and_reset():
    cpu, gpu = rollout('cpu'), rollout('cuda:0')
    max_diffs = {}
    for tick, (a, b) in enumerate(zip(cpu, gpu)):
        for name in a:
            if not np.issubdtype(a[name].dtype, np.floating):
                np.testing.assert_array_equal(a[name], b[name], err_msg=f'{tick}:{name}')
                continue
            # Two FP32 balance ULPs at the configured 220kJ battery cap.
            atol = 0.032 if name == 'battery' else (0.01 if name in ('reward', 'energy_j', 'battery_delta_j') else 0.0005)
            np.testing.assert_allclose(a[name], b[name], atol=atol, rtol=1e-5,
                                       err_msg=f'{tick}:{name}')
            max_diffs[name] = max(max_diffs.get(name, 0.0), float(np.abs(a[name] - b[name]).max()))
    print('CPU_CUDA_MAX_ABS_DIFF', max_diffs)
