#!/usr/bin/env python3
"""V309 opt-in freeze of UavNetSim-borrowed networking primitives on Warp.

This is NOT an unmodified UavNetSim port: path-vector, DS payload, GCS,
radio blackout geometry, one-lock PHY and learned mobility remain custom.
Historic V298 launcher and scenario are not modified.
"""
from __future__ import annotations
import shlex
import subprocess
import sys
from scripts.gpu.run_v298_uavnetsim_warp_matd3 import ROOT, build_command as base_build


def build_command(argv: list[str]) -> list[str]:
    locked = ("--v309-uavnetsim-borrowed-core", "--v307-overlap-weighted-sinr",
              "--v307-decouple-wait-ack", "--scenario-set", "--scenario")
    for arg in argv:
        if any(arg == flag or arg.startswith(flag + "=") for flag in locked):
            raise ValueError("V309 owns its source/network configuration: " + arg)
    cmd = base_build(argv)
    cmd.insert(2, "--v309-uavnetsim-borrowed-core")
    return cmd


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    dry = "--dry-run" in args
    args = [a for a in args if a != "--dry-run"]
    try:
        cmd = build_command(args)
    except (ValueError, IndexError) as exc:
        print("V309: " + str(exc), file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
