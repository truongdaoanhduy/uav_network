"""Retained test bodies extracted without changing their assertions."""
from tests._v420_v308_support import *
from tests._v420_v308_trace import *
from tests._v420_v308_simpy import *

@pytest.mark.parametrize("device", DEVICES)
def test_s3_two_hop_relay_queue_full_custody(device: str):
    # Linear 3-node chain: SRC(0) --100m-- RELAY(1) --100m-- DST(2); SRC<->DST blocked.
    coords = [(0.0, 0.0, 50.0), (100.0, 0.0, 50.0), (200.0, 0.0, 50.0)]
    zero_links = {(0, 2), (2, 0)}
    seed = upstream_seed_for_slots({0: 0, 1: 0})

    # --- S3a: RELAY queue FULL (q_cap = 2, prefilled with 2 blocked packets) ---
    sim_full = run_simpy_timeline(
        coords=coords,
        schedule=[{"src": 0, "dst": 2, "next_hop": 1, "pid": 1, "payload_bytes": 20}],
        seed=seed,
        duration_us=15_000,
        max_queue_size=2,
        zero_links=zero_links,
        next_hop_tables={0: {2: 1}, 1: {2: 2}},
        prefill_queue={1: 2},
    )
    assert len(sim_full["ack_tx"]) == 0, "SimPy relay must NOT send MAC ACK when queue is full"
    assert sim_full["delivered_unique"] == 0
    assert len(sim_full["data_tx"]) >= 2, "SimPy source must retain custody and retry"

    net_full = _make_warp_net(
        num_uavs=2,
        coords=coords,
        device=device,
        q_cap=2,
        zero_links=zero_links,
        routes={(0, 2): (1, 2)},  # RELAY has no route for its 2 prefilled packets so they stay queued
    )
    _inject_warp_packets(
        net_full,
        [
            {"radio": 0, "dst": 2, "entries": 1, "pid": 1},
            {"radio": 1, "dst": 0, "entries": 1, "pid": 901},  # no route on RELAY -> keeps queue full
            {"radio": 1, "dst": 0, "entries": 1, "pid": 902},
        ],
        rng_overrides={0: warp_rng_preimage(0, inclusive=False)},
    )
    wt_full = _trace_warp_events(net_full, stop_time_us=15_000)
    assert wt_full["ending_stats"]["stats_mac_ack"] == 0, "Warp relay must NOT ACK when queue full"
    assert wt_full["ending_stats"]["stats_gcs"] == 0
    assert wt_full["ending_stats"]["stats_retry"] >= 1, "Warp source must retain custody and retry"

    # --- S3b: Positive control — RELAY has capacity (2-hop delivery succeeds) ---
    sim_ok = run_simpy_timeline(
        coords=coords,
        schedule=[{"src": 0, "dst": 2, "next_hop": 1, "pid": 1, "payload_bytes": 20}],
        seed=seed,
        duration_us=15_000,
        max_queue_size=4,
        zero_links=zero_links,
        next_hop_tables={0: {2: 1}, 1: {2: 2}},
        use_feed_packet=True,
    )
    assert sim_ok["delivered_unique"] == 1
    # Upstream may ACK retransmissions separately even when app-delivery dedups.
    assert len(sim_ok["ack_rx"]) >= 2

    net_ok = _make_warp_net(
        num_uavs=2,
        coords=coords,
        device=device,
        q_cap=4,
        zero_links=zero_links,
        routes={(0, 2): (1, 2), (1, 2): (2, 1)},
    )
    _inject_warp_packets(
        net_ok,
        [{"radio": 0, "dst": 2, "entries": 1, "pid": 1}],
        rng_overrides={
            0: warp_rng_preimage(0, inclusive=False),
            1: warp_rng_preimage(0, inclusive=False),
        },
    )
    wt_ok = _trace_warp_events(net_ok, stop_time_us=15_000)
    assert wt_ok["ending_stats"]["stats_gcs"] == 1
    assert wt_ok["ending_stats"]["stats_mac_ack"] == 2


@pytest.mark.parametrize("device", DEVICES)
def test_s4_ack_loss_beb_cw_and_ttl_divergence(device: str):
    coords = [(0.0, 0.0, 50.0), (100.0, 0.0, 50.0)]
    seed = upstream_seed_for_slots({0: 0})
    expected_cw = (31, 63, 127, 255, 511)

    # 1) Unmodified SimPy with reverse ACK loss
    sim = run_simpy_timeline(
        coords=coords,
        schedule=[{"src": 0, "dst": 1, "next_hop": 1, "pid": 1, "payload_bytes": 20}],
        seed=seed,
        duration_us=40_000,
        drop_ack=True,
    )
    # 2) Warp V307 with reverse path gain=0
    net = _make_warp_net(
        num_uavs=1,
        coords=coords,
        device=device,
        zero_links={(1, 0)},
        routes={(0, 1): (1, 1)},
    )
    _inject_warp_packets(
        net,
        [{"radio": 0, "dst": 1, "entries": 1, "pid": 1}],
        rng_overrides={0: warp_rng_preimage(0, inclusive=False)},
    )
    wt = _trace_warp_events(net, stop_time_us=40_000)

    # --- Part A (MUST MATCH): 5 DATA TX attempts, 0 ACK RX, BEB CW progression ---
    sim_tx_times = [int(e["time_us"]) for e in sim["data_tx"]]
    warp_tx_times = [int(e["time_us"]) for e in wt["tx_starts"] if e["state"] == "TX"]
    assert len(sim_tx_times) == 5
    assert len(warp_tx_times) == 5
    assert len(sim["ack_rx"]) == 0
    assert wt["ending_stats"]["stats_mac_ack"] == 0
    assert wt["ending_stats"]["stats_retry"] == 5
    assert wt["ending_stats"]["stats_drop"] == 1

    # Verify every inter-attempt backoff gap lies strictly within [0, (CW_k - 1) * 20 us]
    # Gap between attempt k-1 end and attempt k start = ACK_TIMEOUT(180) + DIFS(50) + backoff_k
    for times in (sim_tx_times, warp_tx_times):
        for k in range(1, 5):
            prev_end = times[k - 1] + 312
            backoff_us = times[k] - prev_end - 180 - DIFS_US
            max_backoff_us = (expected_cw[k] - 1) * SLOT_US
            assert 0 <= backoff_us <= max_backoff_us, (
                f"Attempt {k} backoff {backoff_us} us outside [0, {max_backoff_us}] for CW={expected_cw[k]}"
            )
            assert backoff_us % SLOT_US == 0

    # --- Part B (DOCUMENTED DIVERGENCE): SimPy increase_ttl() per MAC retry ---
    # With n_drones=2, SimPy drops attempts 3,4,5 at RX (ttl=3,4,5 >= n_drones+1=3),
    # sending only 2 MAC ACKs; Warp increments hops only on forwarding -> sends 5 MAC ACKs.
    warp_ack_tx = [e for e in wt["tx_starts"] if e["state"] == "TX_ACK"]
    assert len(sim["ack_tx"]) == 2
    assert len(sim["ttl_drops"]) == 3
    assert len(warp_ack_tx) == 5
    assert wt["ending_stats"]["stats_ttl"] == 0

__all__ = ['test_s3_two_hop_relay_queue_full_custody', 'test_s4_ack_loss_beb_cw_and_ttl_divergence']
