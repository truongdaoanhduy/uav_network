"""Real Warp CPU observation-contract tests for V387 audit Y5-C10."""
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def _world():
    w = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    assert int(w.network.dims.enable_data_mule) == 1
    assert int(w.network.dims.num_cells) == 400
    return w


def test_data_mule_dirty_fraction_uses_all_origin_cells():
    w = _world()
    n = w.network
    ledger = wp.to_torch(n.data['ledger_gen'])
    ack = wp.to_torch(n.data['ack_origin_gen'])
    ledger[0, 0, :, :] = 0
    ledger[0, 0, :3, :] = 1  # 3 * 400 of 6 * 400 slots are dirty
    ack[0, 0, 6, :] = 0
    w._observe()  # executes actual Warp kernel, not a Python replica
    assert float(w.buffers['obs'].numpy()[0, 0, 11]) == pytest.approx(0.5, abs=1e-6)


def test_active_route_fraction_can_reach_one_for_six_other_radios():
    w = _world()
    n = w.network
    hop = wp.to_torch(n.data['route_hop'])
    expiry = wp.to_torch(n.data['route_expiry'])
    hop[0, 0, :] = -1
    expiry[0, 0, :] = 0
    for dst in range(1, 7):  # five UAVs plus GCS, excluding self=0
        hop[0, 0, dst] = dst
        expiry[0, 0, dst] = 1_000_000
    w._observe()
    assert float(w.buffers['obs'].numpy()[0, 0, 13]) == pytest.approx(1.0, abs=1e-6)


def test_reference_cpu_environment_normalizes_mule_and_routes_consistently():
    """Exercise the independent SimPy/NumPy environment, not a formula stub."""
    from zhang_xue.environment.configuration import EnvConfigV54
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    c = EnvConfigV54(enable_peer_dissemination=True, enable_data_mule_forwarding=True)
    env = ZhangXue7NodePacketEnv(c, seed=44)
    env.reset(seed=44)
    n = env.net
    assert n.enable_data_mule_forwarding
    n.ledger_pos[0, :3, :] = 1
    n.ledger_gen_ts_s[0, :3, :] = 0
    for dest in range(1, 7):
        n.routes[0][dest] = (dest, 1, 0, n.sim_time_us + 1_000_000)
    assert n.count_all_dirty_entries_non_oracle(0, 6) == 3 * env.num_cells
    obs, *_ = env._build_obs_state_mask()
    assert float(obs[0, 11]) == pytest.approx(0.5, abs=1e-6)
    assert float(obs[0, 13]) == pytest.approx(1.0, abs=1e-6)


def test_non_mule_warp_and_reference_keep_own_400_cell_denominator():
    w = _world()
    w.network.dims.enable_data_mule = 0
    led = wp.to_torch(w.network.data['ledger_gen'])
    ack = wp.to_torch(w.network.data['ack_origin_gen'])
    led[0, 0, :, :] = 0
    led[0, 0, 0, :200] = 1
    ack[0, 0, 6, :] = 0
    w._observe()
    assert float(w.buffers['obs'].numpy()[0, 0, 11]) == pytest.approx(0.5, abs=1e-6)

    from zhang_xue.environment.configuration import EnvConfigV54
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    env = ZhangXue7NodePacketEnv(EnvConfigV54(enable_peer_dissemination=True,
                                               enable_data_mule_forwarding=False), seed=44)
    env.reset(seed=44)
    assert not env.net.enable_data_mule_forwarding
    env.net.ledger_pos[0, 0, :200] = 1
    env.net.ledger_gen_ts_s[0, 0, :200] = 0
    assert env.net.count_all_dirty_entries_non_oracle(0, 6) == 200
    obs, *_ = env._build_obs_state_mask()
    assert float(obs[0, 11]) == pytest.approx(0.5, abs=1e-6)
