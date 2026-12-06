#!/usr/bin/env python3
"""V282: Zhang 2024 native DS observation + learned application communication.

Separate from the original Zhang (no learned MAC), original V280 vanilla
MATD3 (heuristic MAC), and other supporting papers. World physics/DS unchanged.
The explicit extension offers masked SILENT, GCS, PEER (peer recipient is
network-selected from legal routes, not another learned head); power is 0.1W.
"""
from __future__ import annotations
import shlex
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
RUNNER=ROOT/'scripts/gpu/run_v81_real_rollout.py'
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'
LEARNER=ROOT/'configs/learners/v85_canonical_matd3_masac_baseline.yaml'
LOCKED=('--algorithm','--actor-observation-mode','--baseline-mode','--replay-action-mode',
        '--scenario','--scenario-set','--learner-config','--resume','--learned-communication',
        '--matd3-actor-bn','--matd3-actor-hidden-bn','--zhang-force-action')

def build_command(argv:list[str])->list[str]:
    # Algorithm explicitly demanded by caller for provenance. Forbid impostor.
    if '--algorithm' not in argv or argv[argv.index('--algorithm')+1] != 'matd3':
        raise ValueError('V282 is hybrid MATD3 only; specify --algorithm matd3')
    for i, arg in enumerate(argv):
        if arg == '--algorithm':continue
        if any(arg == name or arg.startswith(name+'=') for name in LOCKED):
            raise ValueError('V282 locks paper-root experiment setting: '+arg)
    return [sys.executable,str(RUNNER),
        '--scenario',str(SCENARIO),'--learner-config',str(LEARNER),
        '--baseline-mode','canonical_continuous','--replay-action-mode','raw',
        '--actor-observation-mode','zhang_local55','--learned-communication',
        '--scenario-set','enable_peer_dissemination=true',
        '--scenario-set','enable_data_mule_forwarding=true',
        *argv]

def main(argv:list[str]|None=None)->int:
    supplied=list(sys.argv[1:] if argv is None else argv)
    dry='--dry-run' in supplied
    supplied=[x for x in supplied if x!='--dry-run']
    try:cmd=build_command(supplied)
    except (ValueError,IndexError) as exc:
        print('V282: '+str(exc),file=sys.stderr);return 2
    if dry:
        print(shlex.join(cmd));return 0
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

if __name__=='__main__':raise SystemExit(main())
