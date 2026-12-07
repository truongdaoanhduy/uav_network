#!/usr/bin/env python3
"""V311: strict source-derived UavNetSim PHY/MAC on Warp; custom DS/GCS retained."""
from __future__ import annotations

import shlex
import subprocess
import sys
from scripts.gpu.run_v309_uavnetsim_borrowed_core import ROOT, build_command as v309_build


def build_command(argv:list[str])->list[str]:
    if any(x=='--v311-uavnetsim-single-source' or x.startswith('--v311-uavnetsim-single-source=') for x in argv):
        raise ValueError('V311 source flag is owned by the launcher')
    cmd=v309_build(argv)
    cmd.insert(2,'--v311-uavnetsim-single-source')
    return cmd


def main(argv:list[str]|None=None)->int:
    args=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in args
    args=[a for a in args if a!='--dry-run']
    try:
        cmd=build_command(args)
    except (ValueError,IndexError) as exc:
        print('V311: '+str(exc),file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode


if __name__=='__main__':
    raise SystemExit(main())
