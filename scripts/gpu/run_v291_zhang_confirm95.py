#!/usr/bin/env python3
"""V291 Zhang Eq18/28 target decision: m(F)>=0.95, no additional U gate.

V290 speed50/ActorBN/reward/scenario preserved. Distinct experiment MDP.
"""
from __future__ import annotations
import shlex,subprocess,sys
from scripts.gpu.run_v290_zhang_vmax50_bn import ROOT,build_command as v290_build

SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v291_zhang_confirm95_h1000_h50_b20_t40.yaml'


def build_command(argv:list[str])->list[str]:
    if any(v=='--zhang-confirm95-v291' or v.startswith('--zhang-confirm95-v291=') for v in argv):
        raise ValueError('V291 confirm95 option is already locked by launcher')
    cmd=v290_build(argv)
    i=cmd.index('--scenario')
    cmd[i+1]=str(SCENARIO)
    cmd.insert(2,'--zhang-confirm95-v291')
    return cmd


def main(argv:list[str]|None=None)->int:
    args=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in args
    args=[v for v in args if v!='--dry-run']
    try:cmd=build_command(args)
    except (ValueError,IndexError) as exc:
        print('V291: '+str(exc),file=sys.stderr);return 2
    if dry:
        print(shlex.join(cmd));return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode


if __name__=='__main__':
    raise SystemExit(main())
