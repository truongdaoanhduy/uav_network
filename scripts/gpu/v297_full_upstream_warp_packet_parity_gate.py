#!/usr/bin/env python3
"""V297: run fresh ORIGINAL UavNetSim SimPy ↔ current Warp CUDA packet probes.

IMPORTANT: this tool DOES NOT prove full parity. It checks matched events and
produces independently reproducible collision/capture and ACK/TTL counterexamples.
No production kernel, scenario YAML, reward or learner is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.gpu.v170_original_uavnetsim_matched_parity_gate import check_upstream_pin

CASES = ("single_1024", "single_312", "collision_312", "ack_loss_312")
CUDA = ("single_312", "collision_312", "ack_loss_312")
PIN = "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"


def invoke(argv: list[str], destination: Path, *, timeout: int = 180) -> None:
    completed = subprocess.run(
        argv, cwd=ROOT, capture_output=True, text=True,
        timeout=timeout, env=os.environ.copy(), check=False,
    )
    destination.write_text(
        "COMMAND=" + json.dumps(argv) + "\n" +
        f"EXIT_CODE={completed.returncode}\n" +
        "STDOUT:\n" + completed.stdout +
        "\nSTDERR:\n" + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode:
        raise RuntimeError(f"Subprocess failed ({completed.returncode}); see {destination}")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _at(frame: dict, t: int, key: str = "stats_gcs") -> int:
    rows = [x for x in frame["timeline"] if x["time_us"] == t]
    if len(rows) != 1:
        raise ValueError(f"No unique state at time={t} for {frame['case']}")
    return int(rows[0]["stats"][key])


def run(upstream: Path, output: Path, *, python: str, device: str) -> dict:
    upstream = upstream.resolve()
    output = output.resolve()
    if ROOT == output or ROOT in output.parents or upstream == output or upstream in output.parents:
        raise ValueError("Results must remain outside both source trees")
    if check_upstream_pin(upstream) != PIN:
        raise ValueError("Pinned upstream commit drift")
    upstream_trace = output / "upstream_simpy"
    warp_trace = output / "warp_cuda"
    ablation = output / "ablation_capture"
    prod_cw = output / "production_cw"
    for folder in (upstream_trace, warp_trace, ablation, prod_cw):
        folder.mkdir(parents=True, exist_ok=True)

    for case in CASES:
        invoke([
            python, str(ROOT / "scripts/gpu/v163_original_simpy_packet_event_probe.py"),
            "--upstream", str(upstream), "--case", case,
            "--output", str(upstream_trace / (case + ".json")),
        ], upstream_trace / (case + ".stdout.log"))

    for case in CUDA:
        invoke([
            python, str(ROOT / "scripts/gpu/v297_warp_current_packet_probe.py"),
            "--case", case, "--device", device, "--cw-mode", "upstream",
            "--output", str(warp_trace / (case + ".json")),
        ], warp_trace / (case + ".stdout.log"))

    invoke([
        python, str(ROOT / "scripts/gpu/v297_warp_current_packet_probe.py"),
        "--case", "collision_312", "--device", device, "--cw-mode", "upstream",
        "--enable-strongest-capture",
        "--output", str(ablation / "collision_capture.json"),
    ], ablation / "collision_capture.stdout.log")

    invoke([
        python, str(ROOT / "scripts/gpu/v297_warp_current_packet_probe.py"),
        "--case", "single_312", "--device", device, "--cw-mode", "frozen",
        "--output", str(prod_cw / "single_312.json"),
    ], prod_cw / "single_312.stdout.log")

    result_file = output / "REAL_UPSTREAM_VS_FRESH_CUDA_COMPARISON.json"
    invoke([
        python, str(ROOT / "scripts/gpu/v163_compare_original_simpy_vs_warp.py"),
        "--upstream-dir", str(upstream_trace),
        "--warp-dir", str(warp_trace), "--output", str(result_file),
    ], output / "comparison.stdout.log")

    c = _read(result_file)
    if c["status"] != "REAL_UPSTREAM_SIMPY_PACKET_TRACE_COMPARISON_COMPLETE_WITH_DOCUMENTED_MISMATCHES":
        raise ValueError("Unexpected comparison result")
    if not all(d["match"] for d in c["matched_single_packet_312us"].values()):
        raise ValueError("Controlled single-packet timing mismatch")
    if c["simultaneous_collision_capture"]["same_packet_outcomes"] is not False:
        raise ValueError("Expected capture counterexample was not observed")
    if c["ack_loss_and_ttl"]["same_packet_outcomes"] is not False:
        raise ValueError("Expected TTL counterexample was not observed")
    no_capture = _read(warp_trace / "collision_312.json")
    yes_capture = _read(ablation / "collision_capture.json")
    frozen = _read(prod_cw / "single_312.json")
    if (
        no_capture.get("strongest_capture_ablation") is not False
        or yes_capture.get("strongest_capture_ablation") is not True
        or _at(no_capture, 382) != 0
        or _at(yes_capture, 382) != 1
        or frozen["cw_inclusive_upper"] != 1
    ):
        raise ValueError("Capture or frozen-CW counterexample not reproduced")

    source_files = (
        ROOT / "research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py",
        ROOT / "research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py",
        ROOT / "research/zhang_xue/src/zhang_xue/gpu/kernels/mac_rng_v251.py",
    )
    expected_src = hashlib.sha256(source_files[0].read_bytes()).hexdigest()
    for case in CUDA:
        trace = _read(warp_trace / (case + ".json"))
        if trace["device"] != device or trace["source_sha256"] != expected_src:
            raise ValueError("GPU probe source hash/device mismatch: " + case)

    items = sorted(output.rglob("*.json"))
    hashes = {
        str(item.relative_to(output)): hashlib.sha256(item.read_bytes()).hexdigest()
        for item in items if item.name != "V297_PARITY_RECEIPT.json"
    }
    receipt = {
        "status": "VERIFIED_EXACT_MATCH_IN_CONTROLLED_SINGLE_PACKET_BUT_STRICT_UAVNETSIM_PARITY_DISPROVEN",
        "parity_proven": False,
        "controlled_single_packet_match": True,
        "collision_capture_same": False,
        "ack_loss_ttl_same": False,
        "capture_optin_recovers_one_stronger_frame_at_t382": True,
        "upstream_pin": PIN,
        "device": device,
        "capture_used_in_V296": False,
        "frame_bytes_comparable": False,
        "native_upstream_1024B_us": 4328,
        "warp_packed_1_entry_us": 312,
        "target_scenarios_tested": list(CASES),
        "warp_kernel_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in source_files},
        "results_sha256": hashes,
        "scope_limitations": [
            "A2A LoS and manually matched first-backoff RNG; not SionnaRT",
            "Tiny 1–2 sender test, not six UAV + GCS mobility/DS/blackouts",
            "UavNetSim and Warp on-wire evidence payload layouts not byte-identical",
            "No DSDV vs project HELLO-DV entire routing trace parity",
            "No full packet distribution/seed sweep or 1024-environment network A/B",
        ],
    }
    (output / "V297_PARITY_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    return receipt


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--python", default=sys.executable)
    a = p.parse_args(argv)
    result = run(a.upstream, a.output_dir, python=a.python, device=a.device)
    print(json.dumps({
        key: result[key]
        for key in ("status", "parity_proven", "controlled_single_packet_match",
                    "collision_capture_same", "ack_loss_ttl_same",
                    "upstream_pin", "device")
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
