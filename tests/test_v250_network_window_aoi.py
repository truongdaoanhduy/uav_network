"""V250 aligns independent CPU confirmation reward and exact MAC tick airtime."""
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from zhang_xue.communication import common
from zhang_xue.communication.network import SevenRadioCsmaCaNetwork
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.core import ZhangXue7NodePacketEnv
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US, ST_BACKOFF, ST_IDLE

CFG = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs/scenario_v249_energy220k_h1200.yaml"


@pytest.mark.parametrize("older_gen", [90, 100, 101])
def test_independent_cpu_confirmation_uses_novel_packet_age_and_keeps_freshest_pair(older_gen):
    env = ZhangXue7NodePacketEnv(load_scenario(CFG), seed=44)
    env.reset(seed=44)
    net = env.net
    gcs, cid = env.gcs_id, int(np.flatnonzero(env.true_targets)[0])
    env.t = 104

    # Inject two link-decoded DATA packets via the real merge handler and
    # suppress unrelated scheduler traffic. Consume the real reward path.
    def advance_clock(target_us):
        net.sim_time_us = target_us
        return True

    net.run_until_us = advance_clock
    for origin, gen, rx_us in [(0, 100, 104_000_782), (1, older_gen, 105_000_738)]:
        net.sim_time_us = env.epoch_us + rx_us
        net.radios[origin].active_next_hop = gcs
        pkt = common.Packet(
            900 + origin, net.episode_id, common.PKT_DATA, origin, gcs,
            1300 + origin, net.sim_time_us - 312, net.sim_time_us + 1_000_000,
            packed_entries=(common.pack_entry_2x_uint32(origin, cid, gen, 1, 0),),
        )
        net._handle_rx_frame(gcs, origin, pkt)
        *_, info = env.step(np.zeros((6, 2)), np.zeros(6, np.int32))
        assert bool(env.gcs_tp_latch[cid]) == bool(origin)
    latest = max(100, older_gen)
    expected_rx_us = 104_000_782 if older_gen < 100 else 105_000_738
    assert net.gcs_latest_u_s[cid] == latest
    assert net.gcs_last_rx_us[cid] - env.epoch_us == expected_rx_us
    assert net.gcs_last_novel_rx_us[cid] - env.epoch_us == 105_000_738
    # Confirmation freshness is independent from the freshest mapwide pair.
    age_s = 105_000_738 / 1e6 - older_gen
    assert env.confirm_latencies_s == [pytest.approx(age_s)]
    assert info["r_gcs_aoi"] == pytest.approx(env.cfg.w_aoi * np.exp(-age_s / env.cfg.t_ref_s), abs=5.1e-5)


def _seed_hello_warp(device):
    net = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, device=device, seed=44, enable_peer_telemetry=True)
    net.set_channel_gain(np.array([[[0, 0, 1e-8], [0, 0, 0], [1e-8, 0, 0]]], dtype=np.float32))

    def set_array(name, values):
        a = net.data[name]
        wp.copy(a, wp.array(np.asarray(values), dtype=a.dtype, device=device))

    set_array("hello_due", [[NEVER_US] * 3])
    set_array("hello_pending", [[1, 0, 0]])
    set_array("state", [[ST_BACKOFF, ST_IDLE, ST_IDLE]])
    set_array("deadline", [[999_900, NEVER_US, NEVER_US]])
    return net


def _seed_hello_cpu():
    net = SevenRadioCsmaCaNetwork(num_uavs=2, buildings=[], blackout_centers=[], obs_schema_v2=True)
    net.hello_next_us = [common.INF_TIME_US] * net.radio_n
    net.chan_gain[:] = np.array([[0, 0, 1e-8], [0, 0, 0], [1e-8, 0, 0]])
    net.sim_time_us = 999_000
    net._enqueue_hello_dv(0)
    net.radios[0].active_pkt = net.radios[0].pending_hello
    net.radios[0].pending_hello = None
    net.radios[0].mac_state = common.ST_BACKOFF
    net.radios[0].state_end_us = 999_900
    return net


@pytest.mark.parametrize("backend", ["independent_cpu", "warp_cpu", "warp_cuda"])
@pytest.mark.parametrize("dies", [False, True])
def test_cross_tick_airtime_counter_charges_overlap_even_if_radio_dies(backend, dies):
    if backend == "independent_cpu":
        net = _seed_hello_cpu()

        def advance(target):
            net.step_tx_airtime_us.fill(0)
            assert net.run_until_us(target)
            return int(net.step_tx_airtime_us[0])

        def kill():
            net.set_radio_alive(0, False)
    else:
        device = "cpu" if backend == "warp_cpu" else "cuda:0"
        if device == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
        net = _seed_hello_warp(device)

        def advance(target):
            net.step(duration_us=target - int(net.data["now"].numpy()[0]))
            return int(net.data["tx_airtime"].numpy()[0, 0])

        def kill():
            net.set_radio_alive(np.array([[0, 1, 1]], np.uint8))

    counts = [advance(1_000_000)]
    if dies:
        kill()
    counts += [advance(1_000_200), advance(1_001_000)]
    assert counts == ([100, 0, 0] if dies else [100, 200, 140])


@pytest.mark.parametrize("is_ack", [False, True])
def test_cross_tick_data_and_mac_ack_airtime_in_warp(is_ack):
    from zhang_xue.gpu.state_v67 import PKT_DATA, ST_TX, ST_TX_ACK

    net = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, device="cpu", seed=44)

    def set_element(name, key, value):
        a = net.data[name]
        v = a.numpy().copy()
        v[key] = value
        wp.copy(a, wp.array(v, dtype=a.dtype, device="cpu"))

    # Seed an active frame before its scheduled finish and exercise normal
    # finish handling. No receiver locks are required for airtime accounting.
    duration = 120 if is_ack else 312
    set_element("now", 0, 999_900)
    set_element("hello_due", slice(None), NEVER_US)
    set_element("state", (0, 0), ST_TX_ACK if is_ack else ST_TX)
    set_element("deadline", (0, 0), 999_900 + duration)
    if not is_ack:
        set_element("active_slot", (0, 0), 0)
        set_element("q_type", (0, 0, 0), PKT_DATA)
        set_element("q_entries", (0, 0, 0), 1)
    net.step(duration_us=100)
    assert net.data["tx_airtime"].numpy()[0, 0] == 100
    # End on exact frame deadline, not an extra tick or subsequent retransmit.
    net.step(duration_us=duration - 100)
    assert net.data["tx_airtime"].numpy()[0, 0] == duration - 100
