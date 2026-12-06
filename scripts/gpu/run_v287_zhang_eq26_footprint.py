#!/usr/bin/env python3
"""V287 = V286 Zhang-relative NFZ centers with early FOV/footprint recognition."""
from __future__ import annotations

import shlex
import subprocess
import sys

from scripts.gpu.run_v286_zhang_eq26_obstacles import ROOT, build_command as v286_build_command


def build_command(argv: list[str]) -> list[str]:
    cmd=v286_build_command(argv)
    i=cmd.index('--actor-observation-mode')
    if cmd[i+1] != 'zhang_eq26_local95':
        raise ValueError('V287 must extend Zhang Eq.(26) 95D local observation')
    cmd[i+1] = 'zhang_eq26_footprint95'
    return cmd


def main(argv: list[str] | None = None) -> int:
    args=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in args
    args=[x for x in args if x!='--dry-run']
    try:
        cmd=build_command(args)
    except (ValueError,IndexError) as exc:
        print('V287: '+str(exc),file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

if __name__=='__main__':
    raise SystemExit(main())
