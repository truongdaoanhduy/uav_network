#!/usr/bin/env python3
"""Run *real* UavNetSim-vs-Warp V316 GPU packet trace checks in isolated processes.

Each case gets its own CUDA context; this avoids cumulative GPU module/memory
retention across parametrized tests. No production memory preflight is bypassed.
The harness verifies the pinned upstream source and never asserts unrestricted
SimPy/Warp equivalence based on controlled cases.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIN = "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
ALL_HOPS = tuple(range(1, 7))
ALL_PAYLOADS = (20, 508)


def _child(args: argparse.Namespace) -> int:
    try:
        from scripts.gpu.audit_v315_mac_traces import run_case
        got = run_case(num_hops=args.hop, device=args.device,
                       stop_us=args.stop_us, payload_bytes=args.payload)
        checks = {
            "data_timing_exact": got["data_tx_source"] == got["data_tx_warp"],
            "ack_timing_exact": got["ack_tx_source"] == got["ack_tx_warp"],
            "same_radio_overlap_exact": (
                got["source_same_radio_ack_data_overlap_us"]
                == got["warp_same_radio_ack_data_overlap_us"]
            ),
            "one_unique_delivery": (
                got["source_unique_delivered"] == got["warp_unique_delivered"] == 1
            ),
            "no_warp_overflow": got["warp_overflow_at_stop"] == 0,
            "direct_ack_phy_loss_count_exact": (
                got["warp_direct_ack_phy_fail"] == len(got["source_failed_ack"])
            ),
        }
        result = {
            "hops": args.hop, "payload_bytes": args.payload,
            "device": args.device, "stop_us": args.stop_us,
            "checks": checks, "passed": all(checks.values()),
            "source_data": got["data_tx_source"],
            "warp_data": got["data_tx_warp"],
            "source_ack": got["ack_tx_source"],
            "warp_ack": got["ack_tx_warp"],
            "failed_source_ack": got["source_failed_ack"],
        }
    except Exception as exc:
        result = {"hops": args.hop, "payload_bytes": args.payload,
                  "device": args.device, "passed": False,
                  "error": repr(exc), "traceback": traceback.format_exc()}
    args.case_json.write_text(json.dumps(result, indent=2) + "\n")
    return 0 if result["passed"] else 1


def _parse_ints(s: str, allowed: tuple[int, ...]) -> list[int]:
    vals = [int(p.strip()) for p in s.split(",")]
    if not vals or any(v not in allowed for v in vals) or len(set(vals)) != len(vals):
        raise argparse.ArgumentTypeError(f"expected unique members of {allowed}")
    return vals


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--hops", default="1,2,3,4,5,6")
    p.add_argument("--payloads", default="20,508")
    p.add_argument("--stop-us", type=int, default=60000)
    p.add_argument("--timeout-sec", type=int, default=900)
    p.add_argument("--output", type=Path, default=Path("/tmp/v316_isolated_gpu.json"))
    p.add_argument("--child", action="store_true")
    p.add_argument("--hop", type=int)
    p.add_argument("--payload", type=int)
    p.add_argument("--case-json", type=Path)
    args = p.parse_args()
    if args.child:
        if args.hop not in ALL_HOPS or args.payload not in ALL_PAYLOADS or args.case_json is None:
            p.error("child requires valid --hop, --payload, --case-json")
        return _child(args)
    if args.stop_us < 1 or args.timeout_sec < 1:
        p.error("--stop-us and --timeout-sec must be positive")
    try:
        hops = _parse_ints(args.hops, ALL_HOPS)
        payloads = _parse_ints(args.payloads, ALL_PAYLOADS)
    except (argparse.ArgumentTypeError, ValueError) as exc:
        p.error(str(exc))
    source_pin = subprocess.check_output(
        ["git", "-C", str(ROOT / "third_party/UavNetSim"), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if source_pin != PIN:
        raise RuntimeError(f"upstream UavNetSim pin mismatch: {source_pin} != {PIN}")
    upstream = ROOT / "third_party/UavNetSim"
    dirty_status = subprocess.check_output(
        ["git", "-C", str(upstream), "status", "--porcelain"], text=True,
    ).splitlines()
    # Some pinned UavNetSim checkouts track generated __pycache__ bytecode.
    # Ignore *only* those machine-generated artifacts, never Python or configs.
    dirty_source = [
        line[3:] for line in dirty_status
        if len(line) >= 4 and "__pycache__/" not in line[3:]
        and not line[3:].endswith((".pyc", ".pyo"))
    ]
    if dirty_source:
        raise RuntimeError(f"upstream source worktree modified: {dirty_source}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for payload in payloads:
        for hop in hops:
            dest = args.output.with_name(f"{args.output.stem}_{payload}B_{hop}hop.json")
            log = args.output.with_name(f"{args.output.stem}_{payload}B_{hop}hop.log")
            cmd = [
                sys.executable, str(Path(__file__).resolve()), "--child",
                "--device", args.device, "--payload", str(payload),
                "--hop", str(hop), "--stop-us", str(args.stop_us),
                "--case-json", str(dest)
            ]
            try:
                with log.open("w") as stream:
                    proc = subprocess.run(cmd, cwd=ROOT, stdout=stream,
                                          stderr=subprocess.STDOUT,
                                          timeout=args.timeout_sec, check=False)
                case = json.loads(dest.read_text()) if dest.is_file() else {
                    "passed": False, "error": f"child did not write {dest}"
                }
                if proc.returncode != 0:
                    case["passed"] = False
                    case["exit_code"] = proc.returncode
            except subprocess.TimeoutExpired:
                case = {"passed": False, "error": "case timed out"}
            case.update({"hops": hop, "payload_bytes": payload, "log": str(log)})
            results.append(case)
            report = {
                "source_commit": source_pin, "device": args.device,
                "upstream_source_files_clean": True,
                "ignored_upstream_generated_bytecode_paths": [
                    line[3:] for line in dirty_status
                    if len(line) >= 4 and line[3:] not in dirty_source
                ],
                "stop_us": args.stop_us,
                "requested_cases": len(hops) * len(payloads),
                "finished_cases": len(results),
                "passed_cases": sum(x["passed"] for x in results),
                "full_12_case_matrix_requested": (set(hops) == set(ALL_HOPS)
                                                  and set(payloads) == set(ALL_PAYLOADS)),
                "full_original_simpy_equivalence_proven": False,
                "cases": results,
            }
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(f'{payload}B/{hop}hop pass={case["passed"]}, '
                  f'{report["passed_cases"]}/{len(results)}', flush=True)
    return 0 if all(x["passed"] for x in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
