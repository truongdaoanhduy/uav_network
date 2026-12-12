#!/usr/bin/env python3
"""V294: TD3/MATD3 reference parity + DDPG 3e-3 head initialization ablation.

V293 comparator remains exactly unchanged. Preserves 15/10/3, all rewards,
physical parameters, learned communication, actor 95D, BN and seeds.
"""
from __future__ import annotations
import shlex,subprocess,sys
from scripts.gpu.run_v293_smaller_scenario import ROOT, SCENARIO, build_command as v293_build


def build_command(argv:list[str])->list[str]:
    if any(a=='--ddpg-small-head-v294' or a.startswith('--ddpg-small-head-v294=') for a in argv):
        raise ValueError('V294 experimental initialization flag is launcher-owned')
    cmd=v293_build(argv)
    cmd.insert(2,'--ddpg-small-head-v294')
    return cmd


def main(argv:list[str]|None=None)->int:
    args=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in args
    args=[a for a in args if a!='--dry-run']
    try:cmd=build_command(args)
    except (ValueError,IndexError) as exc:
        print('V294: '+str(exc),file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

if __name__=='__main__':
    raise SystemExit(main())
