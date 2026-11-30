"""Network gate input-space properties: tampering cannot create parity claims."""
from __future__ import annotations
from copy import deepcopy
import itertools
import pytest

from scripts.gpu.v170_original_uavnetsim_matched_parity_gate import (
    CASES, make_probe_command, validate_comparison,
)

NAMES = ("single_data_start", "single_MAC_ACK_start", "single_MAC_ACK_complete")
TIMINGS = (("single_data_start", "warp_t_us", 50),
           ("single_MAC_ACK_start", "warp_t_us", 372),
           ("single_MAC_ACK_complete", "warp_first_counter_t_us", 492))


def matched_timings(bits):
    return {
        name: {"upstream_t_us": [time], field: [time], "match": matching}
        for (name, field, time), matching in zip(TIMINGS, bits)
    }


@pytest.mark.parametrize("bits", list(itertools.product((False, True), repeat=3)))
def test_every_timestamp_truth_assignment_fails_closed_except_all_true(bits):
    report = {
        "status": "REAL_UPSTREAM_SIMPY_PACKET_TRACE_COMPARISON_COMPLETE_WITH_DOCUMENTED_MISMATCHES",
        "matched_single_packet_312us": matched_timings(bits),
        "warp_V157_frozen_full_mission_parity": False,
        "canonical_frozen_scenario_unmodified": True,
    }
    if all(bits):
        validate_comparison(report)
    else:
        with pytest.raises(ValueError, match="timestamps"):
            validate_comparison(report)


@pytest.mark.parametrize("tamper", (
    {"warp_V157_frozen_full_mission_parity": True},
    {"canonical_frozen_scenario_unmodified": False},
    {"matched_single_packet_312us": {}},
    {"status": "FULL_NETWORK_PARITY_PROVEN"},
))
def test_tampered_receipts_are_rejected(tamper):
    report = {
        "status": "REAL_UPSTREAM_SIMPY_PACKET_TRACE_COMPARISON_COMPLETE_WITH_DOCUMENTED_MISMATCHES",
        "matched_single_packet_312us": matched_timings((True, True, True)),
        "warp_V157_frozen_full_mission_parity": False,
        "canonical_frozen_scenario_unmodified": True,
    }
    report.update(tamper)
    with pytest.raises(ValueError):
        validate_comparison(report)


@pytest.mark.parametrize("case", CASES)
def test_every_case_command_selects_backoff_without_fixed_global_seed(case):
    cmd = make_probe_command("python", __import__("pathlib").Path("/original"), __import__("pathlib").Path("/tmp/out"), case)
    assert "--seed" not in cmd
    assert cmd[-2:] == ["--case", case]
