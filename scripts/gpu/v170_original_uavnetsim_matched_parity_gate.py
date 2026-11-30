#!/usr/bin/env python3
"""Reproduce the pinned original-SimPy/Warp packet-event comparison safely.

The original V163 probe intentionally selects per-case upstream seeds that make
the first CSMA/CA backoff agree with the saved Warp trace. DO NOT set --seed 44
on these packet probes: mission training seed and matched backoff seed are not
interchangeable. This runner does NOT claim complete network/mission parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_SHA = "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
CASES = ("single_1024", "single_312", "collision_312", "ack_loss_312")


def make_probe_command(python: str, upstream: Path, output: Path, case: str) -> list[str]:
    if case not in CASES:
        raise ValueError(f"Unrecognized parity case: {case!r}")
    return [
        python,
        str(ROOT / "scripts/gpu/v163_original_simpy_packet_event_probe.py"),
        "--upstream", str(upstream),
        "--output", str(output),
        "--case", case,
        # Intentionally NO --seed: V163 chooses a matched-backoff seed.
    ]


def make_compare_command(python: str, probes: Path, warp: Path, output: Path) -> list[str]:
    return [
        python,
        str(ROOT / "scripts/gpu/v163_compare_original_simpy_vs_warp.py"),
        "--upstream-dir", str(probes),
        "--warp-dir", str(warp),
        "--output", str(output),
    ]


def check_upstream_pin(upstream: Path) -> str:
    git = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True, timeout=20,
    )
    sha = git.stdout.strip()
    if sha != ORIGINAL_SHA:
        raise ValueError(f"UavNetSim source drift: actual={sha} expected={ORIGINAL_SHA}")
    dirty = subprocess.run(
        ["git", "-C", str(upstream), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True, text=True, check=True, timeout=20,
    )
    # Original v2 upstream accidentally tracks CPython bytecode under
    # routing/qmr/__pycache__. Importing the unmodified original source
    # regenerates those .pyc files, so a strict git-clean check is unsound.
    # Still fail closed for any change outside generated Python bytecode.
    changed = [
        line[3:]
        for line in dirty.stdout.splitlines()
        if line[3:] and not (
            line[3:].endswith((".pyc", ".pyo"))
            and "/__pycache__/" in "/" + line[3:]
        )
    ]
    if changed:
        raise ValueError("UavNetSim tracked source is modified despite the pinned HEAD: " + repr(changed))
    return sha


def validate_comparison(data: dict) -> None:
    if data.get("status") != "REAL_UPSTREAM_SIMPY_PACKET_TRACE_COMPARISON_COMPLETE_WITH_DOCUMENTED_MISMATCHES":
        raise ValueError("Not an original packet-event comparison receipt")
    matches = data.get("matched_single_packet_312us")
    if not isinstance(matches, dict) or set(matches) != {
        "single_data_start", "single_MAC_ACK_start", "single_MAC_ACK_complete",
    }:
        raise ValueError("Controlled packet/ACK timestamps failed parity")
    for name, result in matches.items():
        rhs_key = ("warp_first_counter_t_us" if name == "single_MAC_ACK_complete"
                   else "warp_t_us")
        lhs = result.get("upstream_t_us") if isinstance(result, dict) else None
        rhs = result.get(rhs_key) if isinstance(result, dict) else None
        if (not isinstance(lhs, list) or not isinstance(rhs, list)
                or len(lhs) != 1 or len(rhs) != 1
                or type(lhs[0]) is not int or type(rhs[0]) is not int
                or lhs != rhs or result.get("match") is not True):
            raise ValueError(f"Controlled packet/ACK timestamps mismatch: {name}")
    if data.get("warp_V157_frozen_full_mission_parity") is not False:
        raise ValueError("Cannot mark full mission parity proven")
    if data.get("canonical_frozen_scenario_unmodified") is not True:
        raise ValueError("Comparison must not modify the frozen scenario")


def invoke(command: list[str], log_path: Path) -> None:
    finished = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    log_path.write_text(
        "argv=" + json.dumps(command, ensure_ascii=False) +
        f"\nexit_code={finished.returncode}\n" +
        "=== stdout ===\n" + finished.stdout +
        "\n=== stderr ===\n" + finished.stderr,
        encoding="utf-8",
    )
    if finished.returncode:
        raise RuntimeError(f"Original UavNetSim parity command failed: {log_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warp-dir", type=Path, default=ROOT / "tests/fixtures/v163_warp_cpu")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    upstream = args.upstream.resolve()
    warp = args.warp_dir.resolve()
    out = args.output_dir.resolve()
    if out == ROOT or ROOT in out.parents or out == upstream or upstream in out.parents:
        raise ValueError("Parity artifacts must be outside both frozen source trees")
    sha = check_upstream_pin(upstream)
    for case in CASES[1:]:
        if not (warp / f"{case}.json").is_file():
            raise FileNotFoundError(warp / f"{case}.json")
    out.mkdir(parents=True, exist_ok=True)
    probes = out / "upstream_matched"
    probes.mkdir(exist_ok=True)
    for case in CASES:
        invoke(
            make_probe_command(args.python, upstream, probes / f"{case}.json", case),
            out / f"{case}.stdout.log",
        )
    compare_out = out / "original_vs_warp_comparison.json"
    invoke(
        make_compare_command(args.python, probes, warp, compare_out),
        out / "comparison.stdout.log",
    )
    result = json.loads(compare_out.read_text(encoding="utf-8"))
    validate_comparison(result)
    upstream_seeds = {}
    for case in CASES:
        original = json.loads((probes / f"{case}.json").read_text(encoding="utf-8"))
        if original.get("upstream_commit") != ORIGINAL_SHA or original.get("source_code_modified") is not False:
            raise ValueError(f"Unexpected provenance for {case}")
        upstream_seeds[case] = original["seed"]
    receipt = {
        "status": "PASS_ISOLATED_PACKET_EVENTS_ONLY",
        "upstream_commit": sha,
        "original_source_unmodified": True,
        "original_packet_cases": list(CASES),
        "matched_backoff_seed_auto_selected_per_case": upstream_seeds,
        "warp_trace_fixture_sha256": {
            case: hashlib.sha256((warp / f"{case}.json").read_bytes()).hexdigest()
            for case in CASES[1:]
        },
        "matched_time_us": result["matched_single_packet_312us"],
        "full_uavnetsim_parity_proven": False,
        "frozen_v157_mission_parity_proven": False,
        "known_differences": ["capture", "TTL/retransmissions", "default 1024B airtime", "queue/routing/PHY"],
    }
    (out / "V170_PACKET_PARITY_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
