#!/usr/bin/env python3
"""V279 entrypoint: 3 pooled DS maps + native X/Y telemetry (353-D actor).

Lock the V275 H1000 scene and vanilla 2-D MATD3/MASAC baseline; keep legacy
553-D runs reproducible through run_v81_real_rollout.py. All other runner
flags (e.g. --algorithm, --envs, --steps, --output) pass through unchanged.
"""
from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts/gpu/run_v81_real_rollout.py"
SCENARIO = ROOT / "research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml"
LEARNER = ROOT / "configs/learners/v85_canonical_matd3_masac_baseline.yaml"

# Avoid accidental 553-D replay/checkpoint or a mismatch between observation
# provenance and the declared scenario/baseline in scientific results.
_LOCKED_OPTIONS = (
    "--actor-observation-mode",
    "--baseline-mode",
    "--replay-action-mode",
    "--scenario",
    "--scenario-set",
    "--learner-config",
    "--resume",
)


def build_command(argv: list[str]) -> list[str]:
    for value in argv:
        for option in _LOCKED_OPTIONS:
            if value == option or value.startswith(option + "="):
                raise ValueError(f"V279 fixed 353-D scenario cannot override {option}")
    return [
        sys.executable, str(RUNNER),
        "--scenario", str(SCENARIO),
        "--learner-config", str(LEARNER),
        "--baseline-mode", "canonical_continuous",
        "--replay-action-mode", "raw",
        "--actor-observation-mode", "ds_lean353",
        *argv,
    ]


def main(argv: list[str] | None = None) -> int:
    supplied = list(sys.argv[1:] if argv is None else argv)
    dry = "--dry-run" in supplied
    supplied = [arg for arg in supplied if arg != "--dry-run"]
    try:
        cmd = build_command(supplied)
    except ValueError as exc:
        print(f"V279: {exc}", file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
