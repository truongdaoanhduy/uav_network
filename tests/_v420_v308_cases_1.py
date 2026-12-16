"""Retained test bodies extracted without changing their assertions."""
from tests._v420_v308_support import *
from tests._v420_v308_trace import *
from tests._v420_v308_simpy import *

def test_s0_upstream_submodule_present_and_pinned():
    assert UPSTREAM_DIR.is_dir(), f"Missing {UPSTREAM_DIR}"
    if (UPSTREAM_DIR / ".git").exists():
        sha = subprocess.check_output(
            ["git", "-C", str(UPSTREAM_DIR), "rev-parse", "HEAD"], text=True
        ).strip()
        assert sha == EXPECTED_UPSTREAM_SHA


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "entries,payload_bytes,expected_airtime_us",
    [
        (1, 20, 312),     # Controlled 312 us frame
        (62, 508, 2264),  # V305 K=62 DATA frame (280 + 32*62 = 2264 us)
    ],
)
def test_s1_single_hop_clean_unicast(device: str, entries: int, payload_bytes: int, expected_airtime_us: int):
    coords = [(0.0, 0.0, 50.0), (100.0, 0.0, 50.0)]
    seed = upstream_seed_for_slots({0: 0})

    sim = run_simpy_timeline(
        coords=coords,
        schedule=[{"src": 0, "dst": 1, "next_hop": 1, "pid": 1, "payload_bytes": payload_bytes}],
        seed=seed,
        duration_us=20_000,
        use_feed_packet=False,
    )
    net = _make_warp_net(
        num_uavs=1,
        coords=coords,
        device=device,
        routes={(0, 1): (1, 1)},
    )
    _inject_warp_packets(
        net,
        [{"radio": 0, "dst": 1, "entries": entries, "pid": 1}],
        rng_overrides={0: warp_rng_preimage(0, inclusive=False)},
    )
    wt = _trace_warp_events(net, stop_time_us=20_000)

    # Exact airtime and event counts
    assert sim["delivered_unique"] == 1
    assert len(sim["data_tx"]) == 1
    assert len(sim["ack_tx"]) == 1
    assert len(sim["ack_rx"]) == 1
    assert wt["ending_stats"]["stats_gcs"] == 1
    assert wt["ending_stats"]["stats_mac_ack"] == 1
    assert wt["ending_stats"]["stats_retry"] == 0

    sim_tx_start = int(sim["data_tx"][0]["time_us"])
    sim_ack_start = int(sim["ack_tx"][0]["time_us"])
    sim_ack_end = int(sim["ack_rx"][0]["time_us"])
    sim_e2e_us = float(sim["e2e_delay_us"][0])

    w_tx = [e for e in wt["tx_starts"] if e["state"] == "TX"][0]
    w_ack = [e for e in wt["tx_starts"] if e["state"] == "TX_ACK"][0]
    w_tx_start = int(w_tx["time_us"])
    w_tx_end = int(w_tx["deadline_us"])
    w_ack_start = int(w_ack["time_us"])
    w_ack_end = int(w_ack["deadline_us"])

    assert w_tx_end - w_tx_start == expected_airtime_us
    assert w_ack_start - w_tx_end == SIFS_US
    assert w_ack_end - w_ack_start == TX_MAC_ACK_US
    assert abs(w_tx_start - sim_tx_start) <= 20
    assert abs(w_ack_start - sim_ack_start) <= 20
    assert abs(w_ack_end - sim_ack_end) <= 20
    assert abs(w_tx_end - sim_e2e_us) <= 20


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "d_sig,d_int,int_dur_us,expected_pass",
    [
        (100.0, 100.0, 120, True),   # DATA 2264 us + ACK 120 us (5.30%): SINR = +12.72 dB -> PASS
        (100.0, 100.0, 440, True),   # DATA 2264 us + HELLO 440 us (19.43%): SINR = +7.10 dB -> PASS
        (150.0, 100.0, 440, False),  # DATA 2264 us + HELLO 440 us (19.43%): SINR = +3.58 dB -> FAIL
    ],
)
def test_s2_hidden_terminal_partial_overlap(
    device: str, d_sig: float, d_int: float, int_dur_us: int, expected_pass: bool
):
    # Geometry: TX0 (-d_sig, 0, 50) -> GCS/RX (0, 0, 50) <- TX1 (+d_int, 0, 50)
    # Link (TX0, TX1) is NLoS urban (d >= 200 m -> P_cca <= -101 dBm < -82 dBm): true hidden terminal.
    coords = [(-d_sig, 0.0, 50.0), (d_int, 0.0, 50.0), (0.0, 0.0, 50.0)]
    los_overrides = {(0, 1): False, (1, 0): False}
    seed = upstream_seed_for_slots({0: 0, 1: 0})

    # 1) Unmodified UavNetSim SimPy
    sim = run_simpy_timeline(
        coords=coords,
        schedule=[
            {"src": 0, "dst": 2, "next_hop": 2, "pid": 1, "payload_bytes": 508, "start_us": 0},
            {
                "src": 1,
                "dst": 2,
                "next_hop": 2,
                "pid": 2,
                "frame_bits": int_dur_us * 2,  # 2 Mbps -> exact 120 us or 440 us
                "start_us": 500,               # overlaps strictly inside [50, 2314]
                "direct_phy": True,
                "transmission_mode": 1,
            },
        ],
        seed=seed,
        duration_us=10_000,
        los_overrides=los_overrides,
    )
    # V308 reviewer fix: only FIRST attempt [50, 2314] counts; a later
    # MAC retry after ACK timeout can deliver and must not mask first-attempt failure.
    sim_data_rx_ok = any(
        e["packet_id"] == 1 and e["destination"] == 2
        and float(e["time_us"]) <= 2320.0 for e in sim["data_rx"]
    )
    assert sim_data_rx_ok is expected_pass

    # 2) Warp V307 opt-in (overlap_weighted_sinr_optin=True)
    # Schedule TX1 to start at t=500 via backoff=20*slot (DIFS 50 + 22*20 + 10 -> 490..510 us),
    # or exact slot=22 -> t_start = 50 + 22*20 = 490 us (still 100% inside [50, 2314]).
    def _run_warp(overlap_optin: bool) -> int:
        net = _make_warp_net(
            num_uavs=2,
            coords=coords,
            device=device,
            los_overrides=los_overrides,
            overlap_weighted_sinr_optin=overlap_optin,
            enable_peer_telemetry=(int_dur_us == 440),
            routes={(0, 2): (2, 1), (1, 2): (2, 1)},
        )
        # TX0 sends 2264 us DATA at t=50 (slot 0).
        _inject_warp_packets(
            net,
            [{"radio": 0, "dst": 2, "entries": 62, "pid": 1}],
            rng_overrides={
                0: warp_rng_preimage(0, inclusive=False),
                1: warp_rng_preimage(22, inclusive=False),  # t=50 + 440 = 490 us
            },
        )
        if int_dur_us == 440:
            # Trigger HELLO (440 us) on TX1 at t=0 -> transmits [490, 930].
            hp = np.zeros((1, 3), dtype=np.uint8)
            hp[0, 1] = 1
            _put_warp_buf(net, "hello_pending", hp)
        else:
            # Trigger 120 us MAC ACK frame on TX1 at t=490 via ST_SIFS -> transmits [490, 610].
            st = net.data["state"].numpy()
            dl = net.data["deadline"].numpy()
            ad = net.data["ack_dst"].numpy()
            ap = net.data["ack_pid"].numpy()
            st[0, 1] = ST_SIFS
            dl[0, 1] = 490
            ad[0, 1] = 2
            ap[0, 1] = 999
            for k, arr in (("state", st), ("deadline", dl), ("ack_dst", ad), ("ack_pid", ap)):
                _put_warp_buf(net, k, arr)
        # Step just past TX0's first DATA end (2314 us) so retry cannot mask first-attempt PASS/FAIL.
        wt = _trace_warp_events(net, stop_time_us=2400)
        return wt["ending_stats"]["stats_gcs"]

    v307_gcs = _run_warp(overlap_optin=True)
    assert (v307_gcs == 1) is expected_pass

    # Positive counterexample: V305 Peak-Sum baseline falsely fails the PASS cases!
    if expected_pass:
        v305_gcs = _run_warp(overlap_optin=False)
        assert v305_gcs == 0, "V305 Peak-Sum baseline should false-fail under equal-power partial overlap"

__all__ = ['test_s0_upstream_submodule_present_and_pinned', 'test_s1_single_hop_clean_unicast', 'test_s2_hidden_terminal_partial_overlap']
