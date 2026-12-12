"""Sequential real CPU World release gates, preserving historical evidence."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
import numpy as np


def compare_arrays(a, b, path="root", rows=None):
    rows = [] if rows is None else rows
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for key in a:
            compare_arrays(a[key], b[key], path + "/" + key, rows)
    elif isinstance(a, list) and a and isinstance(a[0], dict):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            compare_arrays(x, y, path + "/" + str(i), rows)
    elif isinstance(a, list):
        x, y = np.asarray(a), np.asarray(b)
        assert x.shape == y.shape, path
        rows.append({"field": path, "bit_exact": bool(np.array_equal(x, y)),
                     "max_abs_diff": float(np.max(np.abs(x.astype(float)-y.astype(float)))),
                     "allclose_1e6": bool(np.allclose(x, y, rtol=1e-6, atol=1e-6))})
    else:
        assert a == b, path
    return rows


def main():
    root = Path("audit/v396_matd3_followup")
    evidence = root / "evidence"
    commands = [
        ("REAL_FOUR_ALGO_SMOKE_FINAL_CPU", [str(root / "replay_historical_cpu_gates.py"), "smoke"], 420),
        ("REAL_FOUR_ALGO_RESUME_FINAL_CPU", [str(root / "replay_historical_cpu_gates.py"), "resume"], 600),
        ("NEIGHBOR82_POST_LEGACY_FIX_8STEP_CPU", [str(root / "probe_world_startup.py"),
             "--device", "cpu", "--out", str(evidence / "NEIGHBOR82_POST_LEGACY_FIX_8STEP.json")], 180),
        ("HISTORICAL_111_EVIDENCE_FINAL", ["audit/master_domains_1_to_5/VERIFY_111_EVIDENCE.py"], 30),
    ]
    results = []
    for name, args, seconds in commands:
        command = [sys.executable, "-u", *args]
        with (evidence / (name + ".log")).open("w") as stream:
            stream.write("COMMAND " + json.dumps(command) + "\n"); stream.flush()
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=seconds)
        results.append({"gate": name, "command": command, "exit_code": result.returncode})
        (evidence / "CPU_RELEASE_GATES.json").write_text(json.dumps(results, indent=2)+"\n")
        print(json.dumps(results[-1]), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)
    before = json.loads((evidence / "SANDBOX_WORLD_8STEP_REFERENCE.json").read_text())
    after = json.loads((evidence / "NEIGHBOR82_POST_LEGACY_FIX_8STEP.json").read_text())
    rows = compare_arrays(before, after)
    report = {"scope": "Neighbor82 CPU World, 2 envs, 8 seeded real steps before/after legacy-only ACK fix",
              "all_bit_exact": all(r["bit_exact"] for r in rows),
              "allclose_1e6": all(r["allclose_1e6"] for r in rows),
              "max_abs_diff": max(r["max_abs_diff"] for r in rows), "fields": rows}
    (evidence / "NEIGHBOR82_BEFORE_AFTER_LEGACY_FIX.json").write_text(json.dumps(report, indent=2)+"\n")
    print("NEIGHBOR82_UNCHANGED", json.dumps({k:v for k,v in report.items() if k!="fields"}), flush=True)
    assert report["allclose_1e6"]


if __name__ == "__main__":
    main()
