#!/usr/bin/env python3
"""V289: opt-in Zhang V288 learned-communication Actor Linear-BN-ReLU x2."""
from __future__ import annotations
import shlex,subprocess,sys
from scripts.gpu.run_v288_zhang_reward_aligned import ROOT,build_command as old_build


def build_command(argv:list[str])->list[str]:
    if any(a=='--zhang-actor-hidden-bn-v289' or a.startswith('--zhang-actor-hidden-bn-v289=')
           for a in argv):
        raise ValueError('V289 BatchNorm is already locked by launcher')
    cmd=old_build(argv)
    return cmd[:2]+['--zhang-actor-hidden-bn-v289']+cmd[2:]


def main(argv:list[str]|None=None)->int:
    args=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in args
    args=[a for a in args if a!='--dry-run']
    try:cmd=build_command(args)
    except (ValueError,IndexError) as exc:
        print('V289: '+str(exc),file=sys.stderr);return 2
    if dry:
        print(shlex.join(cmd));return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode


if __name__=='__main__':
    raise SystemExit(main())
