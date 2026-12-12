#!/usr/bin/env python3
"""V286 observation-only extension of V284 using Zhang Eq.(26) NFZ centers.

20 existing urban rectangles are *not* replaced with Zhang's 2 circular NFZs.
The 155D V285 sensor is intentionally retained separately for ablation.
"""
from __future__ import annotations

import shlex
import subprocess
import sys

from scripts.gpu.run_v284_zhang_reward_no_shield import ROOT, build_command as old_build


def build_command(argv: list[str]) -> list[str]:
    if any(x == '--actor-observation-mode' or x.startswith('--actor-observation-mode=') for x in argv):
        raise ValueError('V286 locks the Zhang Eq.(26) observation mode')
    cmd = old_build(argv)
    idx = cmd.index('--actor-observation-mode')
    if cmd[idx+1] != 'zhang_local55':
        raise ValueError('V286 must extend the original 55D Zhang-local observation')
    cmd[idx+1] = 'zhang_eq26_local95'
    return cmd


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    dry_run = '--dry-run' in args
    args = [x for x in args if x != '--dry-run']
    try:
        command = build_command(args)
    except (ValueError, IndexError) as error:
        print('V286: ' + str(error), file=sys.stderr)
        return 2
    if dry_run:
        print(shlex.join(command))
        return 0
    return subprocess.run(command,cwd=ROOT,check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
