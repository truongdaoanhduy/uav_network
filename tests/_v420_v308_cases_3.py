"""Retained test bodies extracted without changing their assertions."""
from tests._v420_v308_support import *
from tests._v420_v308_trace import *
from tests._v420_v308_simpy import *

@pytest.mark.parametrize("device", DEVICES)
def test_s5_multi_flow_contention_1s(device: str):
    n_senders = 5
    gcs_id = n_senders
    radius_m = 80.0
    coords = [
        (
            radius_m * math.cos(2.0 * math.pi * i / n_senders),
            radius_m * math.sin(2.0 * math.pi * i / n_senders),
            50.0,
        )
        for i in range(n_senders)
    ] + [(0.0, 0.0, 50.0)]

    duration_us = 1_000_000  # 1.0 second
    pkts_per_sender = 10     # 10 pkt/s per UAV = 50 offered packets total
    interval_us = duration_us // pkts_per_sender
    seeds = (44, 45, 46)

    sim_pdrs, warp_pdrs = [], []
    sim_retries, warp_retries = [], []
    sim_tputs, warp_tputs = [], []

    for seed in seeds:
        # Build identical arrival schedule (staggered slightly across senders to avoid artificial lockstep)
        schedule = []
        pid = 1
        for k in range(pkts_per_sender):
            for s in range(n_senders):
                schedule.append(
                    {
                        "src": s,
                        "dst": gcs_id,
                        "next_hop": gcs_id,
                        "pid": pid,
                        "payload_bytes": 508,  # 2264 us
                        "start_us": k * interval_us + s * 2_000,
                    }
                )
                pid += 1

        sim = run_simpy_timeline(
            coords=coords,
            schedule=schedule,
            seed=seed,
            duration_us=duration_us + 50_000,
            use_feed_packet=True,
            next_hop_tables={s: {gcs_id: gcs_id} for s in range(n_senders)},
        )
        offered = len(schedule)
        sim_pdr = sim["delivered_unique"] / offered
        sim_retry_per_pkt = max(0, len(sim["data_tx"]) - offered) / offered
        sim_tput_bps = sim["delivered_unique"] * 4528 / (duration_us / 1e6)
        sim_pdrs.append(sim_pdr)
        sim_retries.append(sim_retry_per_pkt)
        sim_tputs.append(sim_tput_bps)

        # Warp V307: inject packets at the exact same arrival timestamps
        net = _make_warp_net(
            num_uavs=n_senders,
            coords=coords,
            device=device,
            routes={(s, gcs_id): (gcs_id, 1) for s in range(n_senders)},
            seed=seed,
        )
        by_time: dict[int, list[dict[str, Any]]] = {}
        for item in schedule:
            by_time.setdefault(int(item["start_us"]), []).append(item)
        cur_t = 0
        for t_arr in sorted(by_time):
            if t_arr > cur_t:
                net.step(duration_us=t_arr - cur_t, max_events=50_000)
                cur_t = t_arr
            _inject_warp_packets(
                net,
                [
                    {
                        "radio": int(it["src"]),
                        "dst": gcs_id,
                        "entries": 62,
                        "pid": int(it["pid"]),
                        "seq": int(it["pid"]),
                    }
                    for it in by_time[t_arr]
                ],
            )
        net.step(duration_us=(duration_us + 50_000) - cur_t, max_events=200_000)
        assert int(net.data["overflow"].numpy()[0]) == 0
        w_gcs = int(net.data["stats_gcs"].numpy()[0])
        w_ret = int(net.data["stats_retry"].numpy()[0])
        warp_pdrs.append(w_gcs / offered)
        warp_retries.append(w_ret / offered)
        warp_tputs.append(w_gcs * 4528 / (duration_us / 1e6))

    mean_sim_pdr = float(np.mean(sim_pdrs))
    mean_warp_pdr = float(np.mean(warp_pdrs))
    mean_sim_tput = float(np.mean(sim_tputs))
    mean_warp_tput = float(np.mean(warp_tputs))

    # Distributional parity gates (Part A5)
    assert mean_sim_pdr >= 0.90 and mean_warp_pdr >= 0.90
    assert abs(mean_sim_pdr - mean_warp_pdr) <= 0.08, (mean_sim_pdr, mean_warp_pdr)
    assert abs(mean_sim_tput - mean_warp_tput) / max(1.0, mean_sim_tput) <= 0.15


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "weak_idx,strong_idx",
    [
        (0, 1),  # 6A: TX0=WEAK(300m), TX1=STRONG(100m) -> exposes V305 cap=False asymmetry
        (1, 0),  # 6B: TX0=STRONG(100m), TX1=WEAK(300m) -> symmetric control
    ],
)
def test_s6_same_slot_collision_capture_symmetry(device: str, weak_idx: int, strong_idx: int):
    # Power delta = 20*log10(300/100) = +9.54 dB > 6.0 dB SINR threshold
    coords = [(0.0, 0.0, 50.0), (0.0, 0.0, 50.0), (0.0, 0.0, 50.0)]
    coords[weak_idx] = (300.0, 0.0, 50.0)
    coords[strong_idx] = (100.0, 0.0, 50.0)
    coords[2] = (0.0, 0.0, 50.0)

    seed = upstream_seed_for_slots({0: 1, 1: 1})
    sim = run_simpy_timeline(
        coords=coords,
        schedule=[
            {"src": 0, "dst": 2, "next_hop": 2, "pid": 1, "payload_bytes": 20},
            {"src": 1, "dst": 2, "next_hop": 2, "pid": 2, "payload_bytes": 20},
        ],
        seed=seed,
        duration_us=10_000,
    )
    # Both start at t = DIFS(50) + 1*SLOT(20) = 70 us; end at t = 382 us.
    sim_rx_382 = [
        e
        for e in sim["data_rx"]
        if int(e["time_us"]) == 382 and e["destination"] == 2
    ]
    assert len(sim_rx_382) == 1
    assert sim_rx_382[0]["source"] == strong_idx
    assert sim_rx_382[0]["sinr_db"] > 6.0

    def _run_warp_collision(enable_cap: bool) -> dict[str, Any]:
        net = _make_warp_net(
            num_uavs=2,
            coords=coords,
            device=device,
            enable_strongest_capture=enable_cap,
            routes={(0, 2): (2, 1), (1, 2): (2, 1)},
        )
        _inject_warp_packets(
            net,
            [
                {"radio": 0, "dst": 2, "entries": 1, "pid": 1},
                {"radio": 1, "dst": 2, "entries": 1, "pid": 2},
            ],
            rng_overrides={
                0: warp_rng_preimage(1, inclusive=False, second_slot=38),
                1: warp_rng_preimage(1, inclusive=False, second_slot=59),
            },
        )
        return _trace_warp_events(net, stop_time_us=1000)

    wt_v307 = _run_warp_collision(enable_cap=True)
    snap_382 = [x for x in wt_v307["timeline"] if x["time_us"] == 382]
    assert len(snap_382) == 1
    assert snap_382[0]["stats"]["stats_gcs"] == 1
    ack_392 = [
        e
        for e in wt_v307["tx_starts"]
        if e["state"] == "TX_ACK" and e["time_us"] == 392 and e["radio"] == 2
    ]
    assert len(ack_392) == 1
    assert ack_392[0]["next_hop"] == strong_idx

    # Counterexample check: V305 cap=False fails symmetry when weak_idx == 0.
    if weak_idx == 0:
        wt_no_cap = _run_warp_collision(enable_cap=False)
        snap_no_cap = [x for x in wt_no_cap["timeline"] if x["time_us"] == 382]
        assert snap_no_cap[0]["stats"]["stats_gcs"] == 0

__all__ = ['test_s5_multi_flow_contention_1s', 'test_s6_same_slot_collision_capture_symmetry']
