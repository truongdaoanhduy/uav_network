#!/usr/bin/env python3
"""V283 locked Zhang Eq.(1) force action with V282 learned communication.

Keeps native F/U DS55, PEER network extension, GCS and kinematic Safety Shield.
Sets F/m via a_max=5m/s2, m=1 and velocity ceiling 15m/s (NOT Zhang vmax50).
No reusing older V282 learned velocity checkpoint. Independent experimental arm.
"""
from __future__ import annotations
import sys
from scripts.gpu.run_v282_zhang_root_learned_comm import build_command as old_build, ROOT
import subprocess,shlex


def build_command(argv: list[str]) -> list[str]:
    if any(x=="--zhang-reward-no-shield" or x.startswith("--zhang-reward-no-shield=") for x in argv):
        raise ValueError("V283 shielded baseline forbids V284 no-shield override")
    cmd=old_build(argv)
    return cmd[:2]+['--zhang-force-action']+cmd[2:]


def main(argv: list[str]|None=None) -> int:
    args=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in args
    args=[x for x in args if x!='--dry-run']
    try:cmd=build_command(args)
    except (ValueError,IndexError) as exc:
        print('V283: '+str(exc),file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd));return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

if __name__=='__main__':raise SystemExit(main())
