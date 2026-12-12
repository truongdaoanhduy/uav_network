"""Regression contracts for V248 freshness bookkeeping and cross-tick RF."""
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.kernels.phy_v67 import G0_1M
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NEVER_US, ST_BACKOFF, ST_IDLE, UAVNETSIM_NOISE_W, UAVNETSIM_SNR_TH_LIN,
)

CFG = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs/scenario_v242_energy220k_candidate.yaml"


def _set(array, key, value):
    values = array.numpy().copy()
    values[key] = value
    wp.copy(array, wp.array(values, dtype=array.dtype, device=array.device))


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


@pytest.mark.parametrize("second_gen", [90, 100, 101])
def test_gcs_freshest_generation_and_rx_timestamp_stay_paired(device, second_gen):
    params = GPUWorldV80Params.from_yaml(CFG, envs=1, device=device, seed=44)
    world = WarpParallelMissionV80(params)
    world.reset()
    w, n = world.buffers, world.network.data
    cid = 399
    epoch = int(n["mission_epoch_us"].numpy()[0])
    assert not w["failed"].numpy()[0]
    _set(n["now"], 0, epoch + 104_000_000)
    _set(w["episode_step"], 0, 104)
    _set(n["hello_due"], slice(None), NEVER_US)
    _set(n["hello_pending"], slice(None), 0)
    _set(n["deadline"], slice(None), NEVER_US)
    _set(n["state"], slice(None), ST_IDLE)
    _set(n["rx_lock"], slice(None), -1)
    _set(n["route_hop"], (0, slice(0, 2), 6), 6)
    _set(n["route_expiry"], (0, slice(0, 2), 6), epoch + 130_000_000)
    _set(n["route_hop"], (0, 6, slice(0, 2)), [0, 1])
    _set(n["route_expiry"], (0, 6, slice(0, 2)), epoch + 130_000_000)
    _set(n["ledger_gen"], (0, 0, 0, cid), 100)
    _set(n["ledger_pos"], (0, 0, 0, cid), 1)
    _set(n["ledger_gen"], (0, 1, 1, cid), second_gen)
    _set(n["ledger_pos"], (0, 1, 1, cid), 1)
    _set(w["truth"], (0, cid), 1)
    gain = np.zeros((1, 7, 7), np.float32)
    gain[0, :2, 6] = gain[0, 6, :2] = 1e-5

    def step(origin):
        _set(n["gain"], slice(None), gain)
        _set(w["mask"], (0, origin, 1), 1)
        request = np.zeros((1, 6), np.int32)
        request[0, origin] = 1
        world.step(
            wp.zeros((1, 6, 2), dtype=wp.float32, device=device),
            wp.array(request, dtype=wp.int32, device=device),
        )
        assert not w["failed"].numpy()[0]
        return int(n["gcs_last_rx_us"].numpy()[0, cid])

    first_rx = step(0)
    assert first_rx > epoch + 104_000_000
    assert not w["gcs_tp"].numpy()[0, cid]
    second_rx = step(1)
    # On the active raw-count profile the older origin contributes to the first
    # confirmation; not accepting it at all would be an incorrect alternative.
    assert w["gcs_tp"].numpy()[0, cid]
    assert n["ledger_pos"].numpy()[0, 6, :2, cid].tolist() == [1, 1]
    latest = max(100, second_gen)
    assert n["gcs_latest"].numpy()[0, cid] == latest
    if second_gen < 100:
        assert second_rx == first_rx
    else:
        # Same-generation novel evidence refreshes the pair as on the CPU.
        assert second_rx > epoch + 105_000_000
    # D2-12 reward uses the last novel packet, preserving the cell pair above.
    assert n["gcs_trigger_gen"].numpy()[0,cid] == second_gen
    trigger_rx = int(n["gcs_trigger_rx_us"].numpy()[0,cid])
    pair_age = (trigger_rx - epoch) / 1e6 - second_gen
    expected = params.r_tp + params.w_aoi * np.exp(-pair_age / params.t_ref_s)
    assert w["reward_components"].numpy()[0, 1] == pytest.approx(expected)


@pytest.mark.parametrize("next_block", ["zero", "below_threshold", "unchanged", "weak_then_recovers"])
def test_cross_tick_hello_requires_decodable_channel_in_each_block(device, next_block):
    net = WarpCompressedRadioNetworkV67(
        1, num_uavs=2, grid_w=2, device=device, seed=44, enable_peer_telemetry=True,
    )
    los = G0_1M / 700**2
    blocked = los * 10**(-12 / 10)
    assert .1 * blocked / UAVNETSIM_NOISE_W < UAVNETSIM_SNR_TH_LIN < .1 * los / UAVNETSIM_NOISE_W
    gain = np.array([[[0., 0., los], [0., 0., 0.], [los, 0., 0.]]], dtype=np.float32)
    net.set_channel_gain(gain)
    field = net.data
    _set(field["hello_due"], slice(None), NEVER_US)
    _set(field["hello_pending"], slice(None), [[1, 0, 0]])
    _set(field["state"], slice(None), [[ST_BACKOFF, ST_IDLE, ST_IDLE]])
    _set(field["deadline"], slice(None), [[999_900, NEVER_US, NEVER_US]])
    net.step(duration_us=1_000_000)
    assert field["rx_lock"].numpy()[0, 2] == 0
    assert field["route_hop"].numpy()[0, 2, 0] == -1
    g = {"zero": 0.0, "unchanged": los}.get(next_block, blocked)
    gain[0, 0, 2] = gain[0, 2, 0] = g
    net.set_channel_gain(gain)
    if next_block == "weak_then_recovers":
        net.step(duration_us=100)
        assert field["rx_lock"].numpy()[0, 2] == 0  # still no late capture
        assert field["rx_corrupt"].numpy()[0, 2] != 0
        gain[0, 0, 2] = gain[0, 2, 0] = los
        net.set_channel_gain(gain)
    net.step(duration_us=1000)
    assert field["route_hop"].numpy()[0, 2, 0] == (0 if next_block == "unchanged" else -1)
    assert field["rx_lock"].numpy()[0, 2] == -1


@pytest.mark.parametrize("next_interferes", [True, False])
def test_cross_tick_interference_is_evaluated_with_its_own_block_power(device, next_interferes):
    net = WarpCompressedRadioNetworkV67(
        1, num_uavs=2, grid_w=2, device=device, seed=44, enable_peer_telemetry=True,
    )
    # Two transmissions overlap at the common receiver on both sides of the
    # boundary. They are hidden to each other (zero mutual gain).
    base = G0_1M / 700**2
    signal_before, interferer_before = (base, 0.0) if next_interferes else (8 * base, base)
    signal_after, interferer_after = (base, base) if next_interferes else (base, 0.0)

    def gains(signal, interferer):
        return np.array([[[0., 0., signal], [0., 0., interferer], [signal, interferer, 0.]]], np.float32)

    net.set_channel_gain(gains(signal_before, interferer_before))
    field = net.data
    _set(field["hello_due"], slice(None), NEVER_US)
    _set(field["hello_pending"], slice(None), [[1, 1, 0]])
    _set(field["state"], slice(None), [[ST_BACKOFF, ST_BACKOFF, ST_IDLE]])
    _set(field["deadline"], slice(None), [[999_900, 999_950, NEVER_US]])
    net.step(duration_us=1_000_000)
    assert field["rx_lock"].numpy()[0, 2] == 0
    net.set_channel_gain(gains(signal_after, interferer_after))
    net.step(duration_us=1000)
    # Newly strong interference must be observed; historical peak from the
    # strong-signal block must not be reused against a different block.
    assert field["route_hop"].numpy()[0, 2, 0] == (-1 if next_interferes else 0)
