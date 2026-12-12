#!/usr/bin/env python3
"""V285 = V284 + locally visible 20-building FOV observation (Zhang Eq. 26).

All V284 action, physical environment, reward, networking and DS settings
remain frozen. This creates a distinct 155D actor/replay/checkpoint ABI.
"""
from __future__ import annotations
import shlex,subprocess,sys
from scripts.gpu.run_v284_zhang_reward_no_shield import build_command as old_build,ROOT


def build_command(argv:list[str])->list[str]:
    if any(v=='--actor-observation-mode' or v.startswith('--actor-observation-mode=') for v in argv):
        raise ValueError('V285 locks observation mode to locally visible buildings')
    cmd=old_build(argv)
    index=cmd.index('--actor-observation-mode')
    if cmd[index+1]!='zhang_local55':
        raise ValueError('V285 must extend the original 55D local observation')
    cmd[index+1]='zhang_local55_building_fov'
    return cmd


def main(argv:list[str]|None=None)->int:
    args=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in args
    args=[x for x in args if x!='--dry-run']
    try:cmd=build_command(args)
    except (ValueError,IndexError) as exc:
        print('V285: '+str(exc),file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd));return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

if __name__=='__main__':
    raise SystemExit(main())
