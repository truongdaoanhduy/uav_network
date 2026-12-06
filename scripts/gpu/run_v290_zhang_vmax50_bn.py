#!/usr/bin/env python3
"""V290: Zhang Table II vmax=50m/s, V289 Actor BN, otherwise same MDP.

Copy of frozen V275/V289 YAML with exactly one scenario parameter altered.
No change to a_max=5m/s², 1s dt, FOV=50m, 95D schema, rewards or Safety Shield.
"""
from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

from scripts.gpu.run_v289_zhang_actor_hidden_bn import ROOT, build_command as old_build

SCENARIO = ROOT/'research/zhang_xue/configs/scenario_v290_zhang_vmax50_h1000_h50_b20_t40.yaml'


def build_command(argv:list[str])->list[str]:
    if any(a=='--zhang-vmax50-v290' or a.startswith('--zhang-vmax50-v290=') for a in argv):
        raise ValueError('V290 speed flag is already locked by launcher')
    # V289's base V282 launcher rejects '--scenario' in caller args.
    cmd=old_build(argv)
    idx=cmd.index('--scenario')
    old=Path(cmd[idx+1])
    if old.resolve()==SCENARIO.resolve():
        raise ValueError('V290 must replace the frozen V289 scenario, not reuse it')
    cmd[idx+1]=str(SCENARIO)
    cmd.insert(2,'--zhang-vmax50-v290')
    return cmd


def main(argv:list[str]|None=None)->int:
    supplied=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in supplied
    supplied=[a for a in supplied if a!='--dry-run']
    try:cmd=build_command(supplied)
    except (ValueError,IndexError) as exc:
        print('V290: '+str(exc),file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd));return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode


if __name__=='__main__':
    raise SystemExit(main())
