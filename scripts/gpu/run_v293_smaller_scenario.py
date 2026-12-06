#!/usr/bin/env python3
"""V293: isolate 15 targets, 10 buildings and 3 network blackouts."""
from __future__ import annotations
import shlex,subprocess,sys
from scripts.gpu.run_v292_zhang_amax10 import ROOT,build_command as v292_build
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v293_t15_b10_no_network3.yaml'

def build_command(argv:list[str])->list[str]:
    if any(a=='--zhang-smaller-scene-v293' or a.startswith('--zhang-smaller-scene-v293=') for a in argv):
        raise ValueError('V293 scenario flag is locked by the launcher')
    cmd=v292_build(argv)
    idx=cmd.index('--scenario')
    cmd[idx+1]=str(SCENARIO)
    cmd.insert(2,'--zhang-smaller-scene-v293')
    return cmd

def main(argv:list[str]|None=None)->int:
    args=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in args
    args=[a for a in args if a!='--dry-run']
    try:cmd=build_command(args)
    except (ValueError,IndexError) as exc:
        print('V293: '+str(exc),file=sys.stderr);return 2
    if dry:
        print(shlex.join(cmd));return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

if __name__=='__main__':
    raise SystemExit(main())
