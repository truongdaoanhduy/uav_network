"""V395 opted-in three independently learned RF powers (HELLO/DATA/ACK), 100 mW hard cap.

Tests this new recovery branch, not the unchanged historical V395 commit.
"""
import pytest
import torch


def test_default_runner_is_matd3_with_three_rf_heads_and_matching_observation():
    from baselines_clean.unified_e2e_train_eval_2xt4 import (
        P_MIN_W, P_MAX_W, P_ACK_MAX_W, WarpOneHopZeroSyncAdapter, build_parser,
    )

    args = build_parser().parse_args([])
    assert args.algo == "matd3"
    assert (args.cont_dim, args.obs_dim, args.disc_dim) == (5, 91, 8)
    assert (P_MIN_W, P_MAX_W, P_ACK_MAX_W) == (.025, .1, .1)
    a = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=torch.float32)
    torch.testing.assert_close(
        WarpOneHopZeroSyncAdapter._norm_to_watts(a),
        torch.tensor([.025, .025, .0625, .1, .1], dtype=torch.float32),
        atol=1e-7, rtol=0,
    )


def test_neighbor82_world_preflight_respects_100mw_actor_radio_cap():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.state_v67 import SOURCE_PHY_ACK_CAP
    from zhang_xue.mobility.rotary_energy import steady_full_step_reserve_j

    world = make_one_hop_world_v365(
        envs=1, seed=44, device="cpu", hello_frame_bytes=82,
        neighbor82_v377=True, learned_ack_power_v392=True,
        horizon=12,
    )
    p = world.params
    max_dc = world.pa_static_w + world.pa_slope * .1
    # V388 TX-union power accounting shares one PA static load across
    # overlapping PHY ACK sidecars. Each concurrent ACK adds only its
    # RF-dependent PA slope; multiplying the full static PA by 8 would
    # contradict radio_energy_v383.debit_actual_radio_v383 (V410 too).
    radio_bound = (max(max_dc, float(p.radio_rx_power_w_v345))
                   + SOURCE_PHY_ACK_CAP * world.pa_slope * .1)
    assert radio_bound == pytest.approx(5.0, abs=1e-7)
    expected = steady_full_step_reserve_j(
        p.v_max_mps, p.dt_s, .1, radio_power_w=radio_bound,
    ) * (1. + 1e-5)
    assert world.full_step_reserve_j == pytest.approx(expected, rel=1e-7)


def test_neighbor82_rejects_unbounded_hello_or_data_before_mutating_radio():
    import warp as wp
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365

    world = make_one_hop_world_v365(
        envs=1, seed=44, device="cpu", hello_frame_bytes=82,
        neighbor82_v377=True, learned_ack_power_v392=True,
        horizon=12,
    )
    xy = wp.zeros((1, 6, 2), dtype=wp.float32, device="cpu")
    dest = wp.zeros((1, 6), dtype=wp.int32, device="cpu")
    valid = torch.full((1, 6), .1, dtype=torch.float32)
    excessive = torch.full((1, 6), .5, dtype=torch.float32)
    before_hello = world.network.data["hello_power_setting"].numpy().copy()
    before_data = world.network.data["data_power_setting"].numpy().copy()

    for h, d in ((excessive, valid), (valid, excessive)):
        with pytest.raises(ValueError, match="power|Power"):
            world.step_radio_power(xy, dest, h, d, strict=True)
        assert (world.network.data["hello_power_setting"].numpy() == before_hello).all()
        assert (world.network.data["data_power_setting"].numpy() == before_data).all()


def test_real_cpu_91d_world_executes_three_separate_power_actions():
    from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter

    adapter = WarpOneHopZeroSyncAdapter(
        num_envs=1, device="cpu", seed=44, horizon=12,
        learned_ack_power_v392=True, strict_host_checks=True,
    )
    obs = adapter.reset(seed=44)
    assert tuple(obs.shape) == (1, 6, 91)
    assert adapter.cont_dim == 5
    assert adapter.world.network.dims.ack_power_control_v392 == 1
    action = torch.zeros((1, 6, 5), dtype=torch.float32)
    action[..., 2] = 1.0   # HELLO -> 0.100 W
    action[..., 3] = -1.0  # DATA  -> 0.025 W
    action[..., 4] = 0.0   # ACK   -> 0.0625 W
    recipient = torch.zeros((1, 6), dtype=torch.uint8)
    _, reward, _, _, _, _ = adapter.step(action, recipient, auto_reset=False)
    assert torch.isfinite(reward).all()
    torch.testing.assert_close(adapter.prior_hello, torch.full((1, 6), .1), atol=1e-6, rtol=0)
    torch.testing.assert_close(adapter.prior_data, torch.full((1, 6), .025), atol=1e-6, rtol=0)
    torch.testing.assert_close(adapter.prior_ack, torch.full((1, 6), .0625), atol=1e-6, rtol=0)
    # GCS is not a learnable UAV; its physical ACK power stays at 100 mW.
    ack = adapter.world.network.data["ack_power_setting_v392"].numpy()
    assert (abs(ack[0, :6] - .0625) < 1e-6).all()
    assert ack[0, 6] == pytest.approx(.1, abs=1e-7)
