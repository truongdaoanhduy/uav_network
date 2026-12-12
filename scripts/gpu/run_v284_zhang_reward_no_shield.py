#!/usr/bin/env python3
"""V284 matched V283 MATD3 Zhang-force, but remove shield; use Zhang Eq29-32 penalty.

Paper penalty -30 per UAV building/no-fly footprint entry or unsafe separation,
-20 per UAV outside AoI (0..1000); all other scenario/network/task settings
remain V283. Separate arm, never resume shielded actor checkpoint.
"""
from __future__ import annotations
import shlex,subprocess,sys
from scripts.gpu.run_v283_zhang_force_learned_comm import build_command as force_build,ROOT

def build_command(argv:list[str])->list[str]:
    if any(x=="--zhang-reward-no-shield" or x.startswith("--zhang-reward-no-shield=") for x in argv):
        raise ValueError("No-shield mode is already fixed in the V284 launcher")
    if any(x=="--strict-braking-terminate" for x in argv):
        raise ValueError("V284 uses reward penalties, not strict collision termination")
    cmd=force_build(argv)
    return cmd[:2]+["--zhang-reward-no-shield"]+cmd[2:]

def main(argv:list[str]|None=None)->int:
    supplied=list(sys.argv[1:] if argv is None else argv)
    dry="--dry-run" in supplied
    supplied=[a for a in supplied if a!="--dry-run"]
    try:cmd=build_command(supplied)
    except (ValueError,IndexError) as err:
        print("V284: "+str(err),file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd));return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

if __name__=="__main__":
    raise SystemExit(main())
