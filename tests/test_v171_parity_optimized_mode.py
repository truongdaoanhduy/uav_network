"""Regression: optimization must never turn failed SimPy/Warp parity into PASS."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts.gpu.v170_original_uavnetsim_matched_parity_gate import validate_comparison

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / "scripts/gpu/v163_compare_original_simpy_vs_warp.py"


def test_optimized_python_rejects_colliding_backoff_preimages(tmp_path):
    warp = tmp_path / "warp"
    warp.mkdir()
    source = ROOT / "tests/fixtures/v163_warp_cpu"
    for filename in ("single_312.json", "collision_312.json", "ack_loss_312.json"):
        shutil.copyfile(source / filename, warp / filename)
    collision_file = warp / "collision_312.json"
    collision = json.loads(collision_file.read_text(encoding="utf-8"))
    seeds = collision["gpu_backoff_rng_initial_seeds"]
    seeds["1"] = seeds["0"]  # Invalid: identical preimages for two senders
    collision_file.write_text(json.dumps(collision), encoding="utf-8")
    output = tmp_path / "must_not_exist.json"
    result = subprocess.run(
        [sys.executable, "-O", str(COMPARE), "--upstream-dir",
         str(ROOT / "tests/fixtures/v163_upstream_simpy"), "--warp-dir", str(warp),
         "--output", str(output)],
        capture_output=True, text=True, check=False, timeout=20,
    )
    assert result.returncode != 0, "Python -O falsely accepted invalid MAC backoff"
    assert not output.exists(), "A failed parity comparison must not write a PASS receipt"


@pytest.mark.parametrize("name,warp_key", [
    ("single_data_start", "warp_t_us"),
    ("single_MAC_ACK_start", "warp_t_us"),
    ("single_MAC_ACK_complete", "warp_first_counter_t_us"),
])
def test_forged_true_match_with_different_timestamps_is_rejected(name, warp_key):
    matched = {
        key: {"upstream_t_us": [time], rhs: [time], "match": True}
        for key, rhs, time in [
            ("single_data_start", "warp_t_us", 50),
            ("single_MAC_ACK_start", "warp_t_us", 372),
            ("single_MAC_ACK_complete", "warp_first_counter_t_us", 492),
        ]
    }
    matched[name][warp_key] = [999]  # Falsified computed match field
    receipt = {
        "status": "REAL_UPSTREAM_SIMPY_PACKET_TRACE_COMPARISON_COMPLETE_WITH_DOCUMENTED_MISMATCHES",
        "matched_single_packet_312us": matched,
        "canonical_frozen_scenario_unmodified": True,
        "warp_V157_frozen_full_mission_parity": False,
    }
    with pytest.raises(ValueError, match="timestamp"):
        validate_comparison(receipt)
