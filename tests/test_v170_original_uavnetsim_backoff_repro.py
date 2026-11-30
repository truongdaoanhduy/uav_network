"""Guard against the actual V170 verification mistake: forcing --seed 44."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.gpu.v170_original_uavnetsim_matched_parity_gate import (
    CASES, ORIGINAL_SHA, check_upstream_pin, main, make_probe_command,
    validate_comparison,
)


def test_probe_commands_never_force_global_mission_seed():
    for case in CASES:
        cmd = make_probe_command(sys.executable, Path("/tmp/original"), Path("/tmp/out.json"), case)
        assert cmd[cmd.index("--case") + 1] == case
        assert "--seed" not in cmd
        assert "44" not in cmd


def test_known_original_upstream_sha_is_pinned():
    assert len(ORIGINAL_SHA) == 40
    with pytest.raises(ValueError, match="Unrecognized parity case"):
        make_probe_command("python", Path("/tmp/repo"), Path("/tmp/out.json"), "not-a-case")


def test_mission_seed_override_is_rejected_before_execution(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--upstream", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--seed", "44"])
    assert exc.value.code == 2
    assert not (tmp_path / "out").exists()


def test_unmatched_rng_fails_closed():
    receipt = {
        "status": "REAL_UPSTREAM_SIMPY_PACKET_TRACE_COMPARISON_COMPLETE_WITH_DOCUMENTED_MISMATCHES",
        "matched_single_packet_312us": {
            "single_data_start": {"match": False, "upstream_t_us": [90], "warp_t_us": [50]},
            "single_MAC_ACK_start": {"match": True, "upstream_t_us": [372], "warp_t_us": [372]},
            "single_MAC_ACK_complete": {"match": True, "upstream_t_us": [492], "warp_first_counter_t_us": [492]},
        },
        "canonical_frozen_scenario_unmodified": True,
        "warp_V157_frozen_full_mission_parity": False,
    }
    with pytest.raises(ValueError, match="timestamps"):
        validate_comparison(receipt)


def test_matched_fixture_keeps_full_mission_parity_false():
    receipt = {
        "status": "REAL_UPSTREAM_SIMPY_PACKET_TRACE_COMPARISON_COMPLETE_WITH_DOCUMENTED_MISMATCHES",
        "matched_single_packet_312us": {
            "single_data_start": {"match": True, "upstream_t_us": [50], "warp_t_us": [50]},
            "single_MAC_ACK_start": {"match": True, "upstream_t_us": [372], "warp_t_us": [372]},
            "single_MAC_ACK_complete": {"match": True, "upstream_t_us": [492], "warp_first_counter_t_us": [492]},
        },
        "canonical_frozen_scenario_unmodified": True,
        "warp_V157_frozen_full_mission_parity": False,
    }
    validate_comparison(receipt)
    receipt["warp_V157_frozen_full_mission_parity"] = True
    with pytest.raises(ValueError, match="mission parity"):
        validate_comparison(receipt)


def test_original_source_drift_is_rejected(monkeypatch, tmp_path):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, stdout="f" * 40 + "\n", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="source drift"):
        check_upstream_pin(tmp_path)



def test_dirty_original_tracked_source_is_rejected(monkeypatch, tmp_path):
    seen = []
    def fake_run(*args, **kwargs):
        seen.append(args[0])
        stdout = ORIGINAL_SHA + "\n" if len(seen) == 1 else " M mac/csma_ca.py\n"
        return subprocess.CompletedProcess(args[0], 0, stdout=stdout, stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="tracked source is modified"):
        check_upstream_pin(tmp_path)
    assert "--untracked-files=no" in seen[1]


def test_artifact_output_cannot_modify_frozen_project_directory(tmp_path):
    # Artifact-dir verification precedes Git and file writes.
    from scripts.gpu.v170_original_uavnetsim_matched_parity_gate import ROOT
    with pytest.raises(ValueError, match="outside both frozen source"):
        main(["--upstream", str(tmp_path), "--output-dir", str(ROOT / "outputs/override")])
    assert not (ROOT / "outputs/override").exists()



def test_upstream_tracked_bytecode_is_ignored_but_source_is_not(monkeypatch, tmp_path):
    seen = []
    def fake_run(*args, **kwargs):
        seen.append(args[0])
        if len(seen) == 1:
            stdout = ORIGINAL_SHA + "\n"
        else:
            stdout = " M routing/qmr/__pycache__/qmr.cpython-312.pyc\n"
        return subprocess.CompletedProcess(args[0], 0, stdout=stdout, stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert check_upstream_pin(tmp_path) == ORIGINAL_SHA


def test_bytecode_and_real_source_changed_together_still_fails(monkeypatch, tmp_path):
    seen = []
    def fake_run(*args, **kwargs):
        seen.append(args[0])
        if len(seen) == 1:
            stdout = ORIGINAL_SHA + "\n"
        else:
            stdout = " M routing/qmr/__pycache__/qmr.cpython-312.pyc\n M mac/csma_ca.py\n"
        return subprocess.CompletedProcess(args[0], 0, stdout=stdout, stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="mac/csma_ca.py"):
        check_upstream_pin(tmp_path)
