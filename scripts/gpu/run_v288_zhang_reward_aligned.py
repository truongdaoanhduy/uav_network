#!/usr/bin/env python3
"""V288: Zhang-inspired Δuncertainty + belief crossing + V284 violation penalties.

The GCS delivery, AoI, MAC, energy, V287 95D geometry, and random scenario
remain unchanged; V288 is a DISTINCT MDP from both V287 and original Zhang.
"""
from __future__ import annotations
import shlex,subprocess,sys
from scripts.gpu.run_v287_zhang_eq26_footprint import ROOT, build_command as old_build


def build_command(argv:list[str])->list[str]:
    if any(a=='--zhang-reward-align-v288' or a.startswith('--zhang-reward-align-v288=') for a in argv):
        raise ValueError('V288 reward is already fixed; do not provide flag')
    cmd=old_build(argv)
    return cmd[:2]+['--zhang-reward-align-v288']+cmd[2:]


def main(argv:list[str]|None=None)->int:
    args=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in args
    args=[x for x in args if x!='--dry-run']
    try:cmd=build_command(args)
    except (ValueError,IndexError) as exc:
        print('V288: '+str(exc),file=sys.stderr);return 2
    if dry:
        print(shlex.join(cmd));return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

if __name__=='__main__':
    raise SystemExit(main())
