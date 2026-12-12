#!/usr/bin/env python3
"""V312 opt-in UavNetSim Greedy/DSDV routing on source-pinned Warp A2A.

Intentionally no Sionna RT (too expensive for thousands of GPU worlds).
Legacy V298–V311 launchers are not modified.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys

from scripts.gpu.run_v311_uavnetsim_single_source import ROOT, build_command as _v311_build


def build_command(argv: list[str]) -> list[str]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--routing', choices=('greedy', 'dsdv'), required=True)
    a, inherited = parser.parse_known_args(argv)
    if any(item == '--v312-upstream-routing' or item.startswith('--v312-upstream-routing=') for item in inherited):
        raise ValueError('V312 routing selector is owned by the launcher')
    cmd = _v311_build(inherited)
    cmd[2:2] = ['--v312-upstream-routing', a.routing]
    return cmd


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    dry = '--dry-run' in args
    args = [item for item in args if item != '--dry-run']
    try:
        cmd = build_command(args)
    except (ValueError, SystemExit) as exc:
        print('V312 invalid arguments: '+str(exc), file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
