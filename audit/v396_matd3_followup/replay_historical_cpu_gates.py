"""Rerun the historical real-World gates without overwriting their evidence.

Only the evidence destination is relocated. The historical scientific commands
and comparisons are executed unchanged, with the current Python and source.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gate", choices=("smoke", "resume"))
    args = parser.parse_args()
    names = {
        "smoke": "RUN_REAL_NEIGHBOR82_FOUR_ALGO_CPU_SMOKES.py",
        "resume": "VERIFY_REAL_NEIGHBOR82_FOUR_RESUMES_CPU.py",
    }
    source = Path("audit/v395_four_algo") / names[args.gate]
    text = source.read_text()
    old = "audit/v395_four_algo/evidence"
    new = "audit/v396_matd3_followup/evidence/fresh_four_algo"
    if text.count(old) != 1:
        raise RuntimeError("Historical gate changed: inspect its output paths before rerunning")
    adjusted = text.replace(old, new)
    print("RELOCATED_HISTORICAL_GATE", json.dumps({
        "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "only_substitution": {old: new}, "gate": args.gate,
    }), flush=True)
    exec(compile(adjusted, str(source), "exec"), {
        "__name__": "__main__", "__file__": str(source.resolve()),
    })


if __name__ == "__main__":
    main()
