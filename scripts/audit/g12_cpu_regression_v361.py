#!/usr/bin/env python3
"""G12 CPU-only regression evidence, never closes G12 without CUDA/long run.

Runs the fresh full end-to-end test in a NEW subprocess and guards existing
G01–G11 source SHA/attestations. CPU PASS is not CUDA PASS.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]


def _check_gate_prerequisites():
    manifest=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    if [x['status'] for x in manifest['gates'][:11]]!=['LOCKED_CPU']*11:
        raise ValueError('G01-G11 must remain locked to audit G12')
    if manifest['gates'][11]['status']!='PENDING':
        raise ValueError('Do not seal G12 with CPU-only evidence')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(f'Refuse to overwrite prior evidence: {a.output}')
    _check_gate_prerequisites()
    from scripts.audit.g12_cpu_capacity_v361 import hardware_probe
    hardware=hardware_probe()
    gpu_status=('BLOCKED_CUDA' if not (
        hardware['torch_cuda_available'] and hardware['warp_cuda_available'])
        else 'NOT_TESTED')
    env=os.environ.copy()
    env['PYTHONPATH']=str(ROOT/'research/zhang_xue/src')+os.pathsep+str(ROOT)
    cases=[
        [sys.executable,'-m','pytest','-q','tests/test_v361_g12_capacity.py'],
        [sys.executable,'-m','pytest','-q','tests/test_v353_full_flow_gate.py'],
        [sys.executable,'scripts/audit/verify_gate_locks_v349.py'],
        [sys.executable,'scripts/audit/verify_fullflow_attestations_v353.py'],
    ]
    executed=[]
    for command in cases:
        st=time.perf_counter()
        proc=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True)
        step={'argv':command,'exit_code':proc.returncode,'wall_seconds':round(time.perf_counter()-st,4),
              'stdout_tail':'\n'.join(proc.stdout.splitlines()[-19:]),
              'stderr_tail':'\n'.join(proc.stderr.splitlines()[-8:])}
        executed.append(step)
        print('RUN',command[-1],'EXIT',proc.returncode,step['stdout_tail'][-200:],flush=True)
        if proc.returncode!=0:
            break
    good=(len(executed)==len(cases) and all(x['exit_code']==0 for x in executed))
    result={
        'version':'V361 G12 CPU regression (not lock)',
        'utc':datetime.now(timezone.utc).isoformat(),
        'git_commit_at_test':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'status':'PASS_CPU_REGRESSION_NOT_G12_LOCK' if good else 'FAIL_CPU_REGRESSION',
        'g12_status':'PENDING',
        'cuda_parity':gpu_status,
        'hardware':hardware,
        'full_20k':'NOT_TESTED',
        'fresh_world':good,
        'full_flow_source_sha256':hashlib.sha256((ROOT/'tests/test_v353_full_flow_gate.py').read_bytes()).hexdigest(),
        'steps':executed,
        'limits':'Proof of narrow CPU reset/replay integration only; GPU parity, 500k replay and long training not run',
    }
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    if not good:
        raise SystemExit(2)


if __name__=='__main__':main()
