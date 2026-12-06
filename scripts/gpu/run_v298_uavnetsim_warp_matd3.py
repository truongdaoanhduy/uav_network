#!/usr/bin/env python3
"""Opt-in V298 A2A+MAC UavNetSim-sourced Warp MATD3, default V295 untouched.

NOTE: DSDV and DS packet formats still differ; this is NOT whole UavNetSim.
"""
from __future__ import annotations
import shlex,subprocess,sys
from scripts.gpu.run_v295_matd3_reference import ROOT,build_command as old_build
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml'

def build_command(argv:list[str])->list[str]:
    if any(x=='--uavnetsim-warp-a2a-v298' or x.startswith('--uavnetsim-warp-a2a-v298=') for x in argv):
        raise ValueError('V298 backend flag is set by the launcher')
    cmd=old_build(argv)
    assert cmd.count('--matd3-reference-v295')==1
    idx=cmd.index('--scenario')
    cmd[idx+1]=str(SCENARIO)
    cmd.insert(2,'--uavnetsim-warp-a2a-v298')
    return cmd

def main(argv:list[str]|None=None)->int:
    args=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in args
    args=[x for x in args if x!='--dry-run']
    try:cmd=build_command(args)
    except (ValueError,IndexError) as exc:
        print('V298: '+str(exc),file=sys.stderr)
        return 2
    if dry:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

if __name__=='__main__':raise SystemExit(main())
