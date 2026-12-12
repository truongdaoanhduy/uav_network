#!/usr/bin/env python3
"""V292: isolated Zhang V291 actor/reward, increase max acceleration to 10m/s²."""
from __future__ import annotations
import shlex,subprocess,sys
from scripts.gpu.run_v291_zhang_confirm95 import ROOT,build_command as v291_build
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v292_zhang_amax10_vmax50_confirm95.yaml'

def build_command(argv:list[str])->list[str]:
    if any(a=='--zhang-amax10-v292' or a.startswith('--zhang-amax10-v292=') for a in argv):
        raise ValueError('V292 acceleration flag is set by the launcher')
    cmd=v291_build(argv)
    i=cmd.index('--scenario')
    cmd[i+1]=str(SCENARIO)
    cmd.insert(2,'--zhang-amax10-v292')
    return cmd

def main(argv:list[str]|None=None)->int:
    args=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in args
    args=[a for a in args if a!='--dry-run']
    try:cmd=build_command(args)
    except (ValueError,IndexError) as exc:
        print('V292: '+str(exc),file=sys.stderr);return 2
    if dry:
        print(shlex.join(cmd));return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

if __name__=='__main__':
    raise SystemExit(main())
