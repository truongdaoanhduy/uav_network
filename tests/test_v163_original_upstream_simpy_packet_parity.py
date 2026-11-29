"""Immutable event-trace fixtures captured from the ACTUAL upstream SimPy stack.

Source: Zihao-Felix-Zhou/UavNetSim pinned at c2703f24; original MAC+PHY+Channel+
Greedy RX+Drone packet processing are called by v163_original_simpy_packet_event_probe.py.
No upstream copy is vendored. Independent reproducibility: clone at pinned commit
and run the probe; not equivalent to full upstream mission simulation.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
U=ROOT/"tests/fixtures/v163_upstream_simpy"
W=ROOT/"tests/fixtures/v163_warp_cpu"
UPSTREAM_SHA="c2703f24eb58cdb557a5f67ded5c7b0368a964ed"


def _load(case,root):
    return json.loads((root/f"{case}.json").read_text())


def test_original_simpy_source_and_payload_1024byte_duration():
    a=_load("single_1024",U)
    assert a["upstream_commit"]==UPSTREAM_SHA
    assert a["source_code_modified"] is False
    assert a["frame_bits"]==8656 and a["data_airtime_us"]==4328
    assert a["summary"]["data_tx"]==1
    assert a["summary"]["mac_ack_rx_succeeded"]==1
    assert a["summary"]["mean_mac_delay_ms"]==4.508


def test_original_simpy_single_312us_matches_warp_real_mac_event_times():
    a=_load("single_312",U)
    b=_load("single_312",W)
    from scripts.gpu.v163_compare_original_simpy_vs_warp import run_comparison
    upstream={k:_load(k,U) for k in ("single_1024","single_312","collision_312","ack_loss_312")}
    warp={k:_load(k,W) for k in ("single_312","collision_312","ack_loss_312")}
    result=run_comparison(upstream,warp)
    assert result["status"].endswith("DOCUMENTED_MISMATCHES")
    assert all(x["match"] for x in result["matched_single_packet_312us"].values())
    assert a["frame_bits"]==624 and a["summary"]["mac_ack_rx_succeeded"]==1
    assert b["ending_stats"]["stats_mac_ack"]==1


def test_simultaneous_collision_stronger_upstream_capture_is_missing_in_warp():
    a=_load("collision_312",U)
    b=_load("collision_312",W)
    upstream_first=[x for x in a["timeline_packet_events"] if x["time_us"]==382
                    and x["type"]=="packet_rx_succeeded" and x.get("packet_type")=="DataPacket"]
    assert len(upstream_first)==1 and upstream_first[0]["source"]==1
    assert upstream_first[0]["sinr_db"]>10.0
    warp_at=[x for x in b["timeline"] if x["time_us"]==382]
    assert len(warp_at)==1 and warp_at[0]["stats"]["stats_gcs"]==0
    assert {x["radio"] for x in b["tx_start_events"] if x["time_us"]==70}=={0,1}
    assert b["gpu_backoff_rng_initial_seeds"]["0"]!=b["gpu_backoff_rng_initial_seeds"]["1"]


def test_upstream_mac_retry_increments_hop_ttl_but_warp_does_not():
    a=_load("ack_loss_312",U)
    b=_load("ack_loss_312",W)
    assert a["summary"]["data_tx"]==b["ending_stats"]["stats_retry"]==5
    assert a["summary"]["mac_ack_tx"]==2
    assert len([x for x in a["timeline_packet_events"]
                if x["type"]=="packet_dropped" and x.get("reason")=="ttl_exceeded"])==3
    assert len([x for x in b["tx_start_events"] if x["state"]=="TX_ACK"])==5
    assert b["ending_stats"]["stats_drop"]==1


def test_reference_trace_fixtures_identify_real_upstream_version_and_scope():
    for name in ("single_1024","single_312","collision_312","ack_loss_312"):
        a=_load(name,U)
        assert a["upstream_commit"]==UPSTREAM_SHA
        assert a["fixture_scope"].startswith("Real upstream Channel A2A")
        assert a["source_code_modified"] is False
        assert a["caution"].startswith("The actual full upstream Simulator")
        assert "mac/csma_ca.py" in a["upstream_source_files_sha256"]
        assert math.isfinite(a["data_airtime_us"])
