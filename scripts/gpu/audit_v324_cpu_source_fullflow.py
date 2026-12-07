#!/usr/bin/env python3
"""V324 CPU-only exact-source networking integration runner.

This is a TEST harness. It derives frozen V313 64-env MATD3 smoke settings
and V323 multi-channel source modifications, swaps *only* devices to CPU.
Do not weaken the CUDA-only official V313 launcher, and do not mark CPU
results as CUDA pass or 20K-episode convergence.
"""
from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.gpu.train_fullflow import build_command, verify_profile_source


def _replace_value(command: list[str], flag: str, value: str) -> None:
    if command.count(flag) != 1:
        raise RuntimeError(f"expected exactly one {flag}")
    command[command.index(flag) + 1] = value


def resolved_cpu_command(output: Path, *, envs: int = 64, steps: int = 5,
                         antenna_height_m: float = 1.5) -> list[str]:
    if envs not in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        raise ValueError("CPU audit envs must be a supported power-of-two between 2 and 1024")
    # Audit-only ceiling: exercise dozens of DSDV expiry/ACK windows on CPU
    # without modifying the GPU production runner or its 20K training profile.
    if not 1 <= steps <= 250:
        raise ValueError("CPU audit steps must be in [1,250]")
    if not math.isfinite(antenna_height_m) or not 0.0 <= antenna_height_m <= 30.0:
        raise ValueError("Invalid GCS antenna height")
    # Resolve the trusted frozen training command with its CUDA-only guard.
    command = build_command([
        "--smoke", "--world-device", "cuda:0", "--learner-device", "cuda:0",
        "--output", str(output),
    ])
    # Deliberately alter *only* the devices and CPU test size; production
    # entry points remain unchanged.
    _replace_value(command, "--world-device", "cpu")
    _replace_value(command, "--learner-device", "cpu")
    _replace_value(command, "--envs", str(envs))
    _replace_value(command, "--steps", str(steps))
    _replace_value(command, "--target-episodes", "0")
    if envs > 128:
        # P02 warmup must cover complete vector transitions. The V313 smoke
        # originally has 128 envs as the learner threshold; for a larger CPU
        # stress test require exactly one complete warmed-up vector step.
        _replace_value(command, "--learning-starts", str(envs))
        _replace_value(command, "--uniform-warmup-transitions", str(envs))
    _replace_value(command, "--replay-capacity", str(max(2*envs, (4096 // envs)*envs)))
    _replace_value(command, "--compact-final-capacity", str(65536))
    if command.count("--canonical-v313") != 1:
        raise RuntimeError("Expected exactly one canonical-variant flag")
    command[command.index("--canonical-v313")] = "--v323-network-candidate"
    command += [
        "--v323-source-multichannel",
        "--v323-gcs-rf-antenna-height-m", str(antenna_height_m),
    ]
    if command.count("--v323-network-candidate") != 1:
        raise RuntimeError("V323 candidate identity absent")
    return command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--gcs-antenna-height-m", type=float, default=1.5)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args(argv)
    profile = verify_profile_source()
    command = resolved_cpu_command(
        a.output, envs=a.envs, steps=a.steps,
        antenna_height_m=a.gcs_antenna_height_m,
    )
    if a.dry_run:
        print(json.dumps({
            "status": "CPU_AUDIT_DRY_RUN",
            "source_pin": profile["borrowed"]["commit"] if "borrowed" in profile and "commit" in profile["borrowed"] else "c2703f24eb58cdb557a5f67ded5c7b0368a964ed",
            "envs": a.envs, "steps": a.steps, "gcs_antenna_height_m": a.gcs_antenna_height_m,
            "device": "cpu",
            "cannot_claim": ["GPU_PARITY", "FULL_20000_EPISODE_CONVERGENCE", "RNG_MT19937_BIT_EXACTNESS"],
        }, indent=2))
        print(shlex.join(command))
        return 0
    a.output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode:
        return result.returncode
    report = json.loads(a.output.read_text())
    if (report.get("v323_uavnetsim_source_multichannel") is not True or
        report.get("v323_gcs_rf_antenna_height_m") != a.gcs_antenna_height_m or
        int(report.get("world_steps", -1)) != a.steps or
        report.get("integration_pass") is not True or
        int(report.get("overflow_checked_steps", -1)) != a.steps):
        raise RuntimeError("CPU V324 postcondition failure")
    print("V324_CPU_SOURCE_NETWORK_FULLFLOW_PASS",
          "worlds", a.envs, "steps", a.steps,
          "replay", report["replay_rows_inserted"],
          "updates", report["updates"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
