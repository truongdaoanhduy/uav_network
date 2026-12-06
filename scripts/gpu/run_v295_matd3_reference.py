#!/usr/bin/env python3
"""V295 MATD3 paper/reference control, frozen V293 world with FIXED MAC.

Explicit separate counterfactual: remove learned categorical comm and BN;
retain Zhang-motion, 15/10/3 geometry, 95D local sensors, DS, GCS and reward.
Adds 4096 uniform warmup transitions unless caller explicitly overrides.
"""
from __future__ import annotations
import subprocess,shlex,sys
from scripts.gpu.run_v293_smaller_scenario import ROOT, build_command as base


def build_command(argv:list[str])->list[str]:
    if any(v in argv for v in ('--matd3-reference-v295','--learned-communication',
                               '--zhang-actor-hidden-bn-v289','--ddpg-small-head-v294',
                               '--matd3-actor-bn','--matd3-actor-hidden-bn')):
        raise ValueError('V295 locks MATD3 reference: continuous XY + fixed MAC; no BN/Gumbel/V294')
    cmd=base(argv)
    for flag in ('--learned-communication','--zhang-actor-hidden-bn-v289'):
        assert cmd.count(flag)==1,flag
        cmd.remove(flag)
    cmd.insert(2,'--matd3-reference-v295')
    if not any(a=='--uniform-warmup-transitions' or a=='--uniform-warmup' for a in cmd):
        cmd.extend(['--uniform-warmup-transitions','4096'])
    return cmd


def main(argv:list[str]|None=None)->int:
    supplied=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in supplied
    supplied=[a for a in supplied if a!='--dry-run']
    try:cmd=build_command(supplied)
    except (ValueError,IndexError) as exc:
        print('V295: '+str(exc),file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

if __name__=='__main__':raise SystemExit(main())
