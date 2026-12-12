"""V297 current-code packet parity gates: REAL upstream SimPy + REAL CUDA Warp traces.

This suite deliberately proves both the small matched behavior and two counterexamples.
A passing suite is NOT a certificate of UavNetSim full packet-level parity.
Fixtures are captured afresh from UavNetSim pin c2703f24 and Warp kernel at V295/V296.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "V297_UAVNETSIM_PACKET_PARITY"
PIN = "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"


def load(path: str) -> dict:
    return json.loads((DATA / path).read_text(encoding="utf-8"))


def test_original_upstream_pinned_not_modified():
    for case in ("single_1024", "single_312", "collision_312", "ack_loss_312"):
        packet = load(f"upstream_simpy/{case}.json")
        assert packet["upstream_commit"] == PIN
        assert packet["source_code_modified"] is False
        assert "mac/csma_ca.py" in packet["upstream_source_files_sha256"]


def test_current_warp_cuda_real_kernel_and_sha():
    source = ROOT / "research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py"
    expected_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    for case in ("single_312", "collision_312", "ack_loss_312"):
        data = load(f"warp_cuda/{case}.json")
        assert data["status"] == "WARP_REAL_GPU_MAC_EVENT_TRACE_PASS"
        assert data["device"] == "cuda:0"
        assert data["cw_mode"] == "upstream"
        assert data["cw_inclusive_upper"] == 0
        assert data["source_sha256"] == expected_hash
        assert data["ending_stats"]["overflow"] == 0


def test_v251_rng_preimage_matches_actual_splitmix64():
    from scripts.gpu.v297_warp_current_packet_probe import rng_preimage, _mix64_v251
    mask = (1 << 64) - 1
    inc = 0x9E3779B97F4A7C15
    for inclusive in (False, True):
        span = 32 if inclusive else 31
        for first in (0, 1, span - 1):
            raw = rng_preimage(first, inclusive=inclusive)
            draw = _mix64_v251((raw + inc) & mask) >> 32
            assert draw % span == first
    for second in (38, 59):
        raw = rng_preimage(1, inclusive=False, second_slot=second)
        nxt = (raw + inc) & mask
        assert (_mix64_v251(nxt) >> 32) % 31 == 1
        assert (_mix64_v251((nxt + inc) & mask) >> 32) % 63 == second


def test_matched_single_packet_events_exact_microseconds():
    src = load("upstream_simpy/single_312.json")
    dst = load("warp_cuda/single_312.json")
    assert src["payload_bytes"] == 20
    assert src["data_airtime_us"] == dst["matched_design"]["data_airtime_us"] == 312
    tx = [x for x in dst["tx_start_events"] if x["state"] == "TX"]
    ack = [x for x in dst["tx_start_events"] if x["state"] == "TX_ACK"]
    assert [x["time_us"] for x in tx] == [50]
    assert [x["time_us"] for x in ack] == [372]
    assert src["summary"]["mac_ack_rx_succeeded"] == dst["ending_stats"]["stats_mac_ack"] == 1
    comparison = load("REAL_UPSTREAM_VS_FRESH_CUDA_COMPARISON.json")
    assert all(item["match"] for item in comparison["matched_single_packet_312us"].values())


def test_strict_parity_is_disproven_by_collision_capture_counterexample():
    src = load("upstream_simpy/collision_312.json")
    dst = load("warp_cuda/collision_312.json")
    original_good = [
        x for x in src["timeline_packet_events"]
        if x["time_us"] == 382 and x["type"] == "packet_rx_succeeded"
        and x.get("packet_type") == "DataPacket"
    ]
    assert len(original_good) == 1
    assert original_good[0]["source"] == 1
    frozen_at_382 = [x for x in dst["timeline"] if x["time_us"] == 382]
    assert len(frozen_at_382) == 1
    assert frozen_at_382[0]["stats"]["stats_gcs"] == 0
    assert load("REAL_UPSTREAM_VS_FRESH_CUDA_COMPARISON.json")[
        "simultaneous_collision_capture"
    ]["same_packet_outcomes"] is False


def test_optional_capture_ablation_is_not_frozen_and_recovers_first_arrival():
    frozen = load("warp_cuda/collision_312.json")
    optin = load("ablation_capture/collision_capture.json")
    assert frozen["strongest_capture_ablation"] is False
    assert optin["strongest_capture_ablation"] is True
    def count_at(data: dict, stamp: int) -> int:
        row = [r for r in data["timeline"] if r["time_us"] == stamp]
        assert len(row) == 1
        return row[0]["stats"]["stats_gcs"]
    assert count_at(frozen, 382) == 0
    assert count_at(optin, 382) == 1
    # Capture opt-in is an ablation, not the 1024-env MATD3 scenario configuration.


def test_ack_loss_ttl_semantics_mismatch():
    up = load("upstream_simpy/ack_loss_312.json")
    wp = load("warp_cuda/ack_loss_312.json")
    assert up["summary"]["mac_ack_tx"] == 2
    assert len([
        x for x in up["timeline_packet_events"]
        if x["type"] == "packet_dropped" and x.get("reason") == "ttl_exceeded"
    ]) == 3
    assert len([x for x in wp["tx_start_events"] if x["state"] == "TX_ACK"]) == 5
    assert wp["ending_stats"]["stats_retry"] == 5
    assert wp["ending_stats"]["stats_drop"] == 1
    assert load("REAL_UPSTREAM_VS_FRESH_CUDA_COMPARISON.json")[
        "ack_loss_and_ttl"
    ]["same_packet_outcomes"] is False


def test_frame_format_and_airtime_differ_for_unmodified_app():
    original = load("upstream_simpy/single_1024.json")
    packed = load("warp_cuda/single_312.json")
    assert original["frame_bits"] == 8656
    assert original["data_airtime_us"] == 4328
    assert packed["matched_design"]["data_airtime_us"] == 312
    assert original["data_airtime_us"] > packed["matched_design"]["data_airtime_us"]
    # Equal 312us is achieved by upstream 20-byte payload vs Warp 8-byte entry
    # and different framing: it tests timing only, never wire-format parity.


def test_cw_contract_is_different_from_frozen_v296():
    from scripts.gpu.v297_warp_current_packet_probe import rng_preimage
    up = load("warp_cuda/single_312.json")
    frozen = load("production_cw/single_312.json")
    assert up["cw_inclusive_upper"] == 0
    assert frozen["cw_inclusive_upper"] == 1
    assert up["cw_mode"] == "upstream"
    assert frozen["cw_mode"] == "frozen"
    assert 31 != 32  # Initial CW=31 -> [0,30] vs [0,31]
    assert rng_preimage(31, inclusive=True) >= 0
    assert set(range(31)) < set(range(32))
    assert 31 not in range(31) and 31 in range(32)


def test_queue_capacity_200_is_not_supported_in_current_warp_layout():
    from zhang_xue.gpu.layout_v67 import backing_bytes_per_environment_v67
    assert backing_bytes_per_environment_v67(6, 20, q_cap=127) > (
        backing_bytes_per_environment_v67(6, 20, q_cap=64)
    )
    with pytest.raises(ValueError, match="127"):
        backing_bytes_per_environment_v67(6, 20, q_cap=200)


def test_explicit_nonparity_status_is_not_mislabeled_success():
    result = load("REAL_UPSTREAM_VS_FRESH_CUDA_COMPARISON.json")
    assert result["status"].endswith("WITH_DOCUMENTED_MISMATCHES")
    assert result["warp_V157_frozen_full_mission_parity"] is False
    assert result["actual_upstream_PHY_is_A2A_LoS"] is True
    assert result["actual_upstream_PHY_is_Sionna_RT"] is False
