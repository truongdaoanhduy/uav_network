#!/usr/bin/env python3
"""V280 policy input: Zhang-inspired native single-cell F/U + XY/network (55D).

Do not change baseline V279 historical runs. Training/eval/replay are selected
consistently via --actor-observation-mode zhang_local55. No CNN or pooling Actor.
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
_LOCKED_OPTIONS = (
    "--actor-observation-mode", "--baseline-mode", "--replay-action-mode",
    "--scenario", "--scenario-set", "--learner-config", "--resume",
)


def build_command(argv: list[str]) -> list[str]:
    for arg in argv:
        for name in _LOCKED_OPTIONS:
            if arg == name or arg.startswith(name+"="):
                raise ValueError(f"V280 fixed local55 mode forbids override of {name}")
    return [
        sys.executable, str(RUNNER),
        "--scenario", str(SCENARIO),
        "--learner-config", str(LEARNER),
        "--baseline-mode", "canonical_continuous",
        "--replay-action-mode", "raw",
        "--actor-observation-mode", "zhang_local55",
        *argv,
    ]


def main(argv: list[str] | None = None) -> int:
    supplied = list(sys.argv[1:] if argv is None else argv)
    dry = "--dry-run" in supplied
    supplied = [arg for arg in supplied if arg != "--dry-run"]
    try:
        cmd = build_command(supplied)
    except ValueError as exc:
        print(f"V280: {exc}", file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
