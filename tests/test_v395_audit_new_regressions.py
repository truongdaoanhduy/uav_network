"""Regression tests for independently verified V395 audit defects."""
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def test_d03_decoded_hello_timestamp_equals_receive_completion():
    w = make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=82, neighbor82_v377=True, learned_ack_power_v392=True)
    xy = torch.zeros((1, 6, 2), dtype=torch.float32)
    route = torch.zeros((1, 6), dtype=torch.int32)
    power = torch.full((1, 6), 0.1, dtype=torch.float32)
    w.set_ack_power_v392(power)
    w.step_radio_power(wp.from_torch(xy), wp.from_torch(route), power, power)
    n = w.network.data
    got = n['hello_rx_at_us'].numpy()[0]
    expiry = n['route_expiry'].numpy()[0]
    valid = (got >= 0) & (expiry > 0)
    assert valid.any(), 'Need at least one real successfully decoded HELLO'
    from zhang_xue.gpu.state_v67 import ROUTE_TTL_US
    assert ((expiry[valid] - got[valid]) == ROUTE_TTL_US).all(), 'Peer age should begin at RX end'


def test_e02_reset_seed_recreates_scene_and_reset_none_starts_new_episode():
    from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
    a = WarpOneHopZeroSyncAdapter(num_envs=1, seed=44, device='cpu', horizon=12)
    one = a.reset(seed=123)
    p1 = a.world.buffers['positions'].numpy().copy()
    truth1 = a.world.buffers['truth'].numpy().copy()
    a.reset(seed=999)
    two = a.reset(seed=123)
    import numpy as np
    np.testing.assert_array_equal(p1, a.world.buffers['positions'].numpy())
    np.testing.assert_array_equal(truth1, a.world.buffers['truth'].numpy())
    assert torch.equal(one, two)
    ep_before = a.world.buffers['episode_id'].numpy().copy()
    a.reset()
    assert (a.world.buffers['episode_id'].numpy() > ep_before).all()


def test_e04_e05_step_kpi_separates_oob_collisions_and_retirement():
    from baselines_clean.unified_e2e_train_eval_2xt4 import compute_v395_step_kpis
    t = lambda x: torch.tensor(x, dtype=torch.float32)
    result = compute_v395_step_kpis(
        pre_battery=t([[120., 100.], [50., 50.]]),
        post_battery=t([[0., 90.], [47., 45.]]),
        retirement_writeoff=t([[110., 0.], [0., 0.]]),
        violations=torch.tensor([[0, 0, 1], [1, 1, 0]], dtype=torch.int32),
        alive_after=torch.tensor([[0, 1], [1, 1]], dtype=torch.bool),
    )
    assert torch.equal(result['collision'], t([0., 1.]))
    assert torch.equal(result['out_of_bounds'], t([1., 0.]))
    assert torch.equal(result['energy_j'], t([20., 8.]))
    assert torch.equal(result['retirement_writeoff_j'], t([110., 0.]))
    assert torch.equal(result['alive_count'], t([1., 2.]))


def test_e04_e05_real_warp_step_reports_separate_kpis():
    from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
    env = WarpOneHopZeroSyncAdapter(num_envs=1, seed=44, device='cpu',
                                   horizon=12, learned_ack_power_v392=True)
    result = env.step(torch.zeros((1, 6, 5), dtype=torch.float32),
                      torch.zeros((1, 6), dtype=torch.int32), auto_reset=False)
    info = result[-1]
    assert all(key in info for key in (
        'collision', 'out_of_bounds', 'energy_j', 'battery_delta_j',
        'retirement_writeoff_j', 'alive_count'))
    assert bool((info['energy_j'] >= 0).all())
    assert bool((info['retirement_writeoff_j'] >= 0).all())
    assert bool((info['energy_j'] <= info['battery_delta_j'] + 1e-4).all())
