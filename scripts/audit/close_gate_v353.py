#!/usr/bin/env python3
"""Run a narrow gate regression AND a FRESH end-to-end V345 world flow.

Mandatory for every new Gxx lock. After validation, a CANDIDATE_CPU becomes
LOCKED_CPU; an existing LOCKED_CPU receives renewed full-flow evidence.
On failure the gate is not closed. No SHA hashes are ever updated by this tool.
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

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json'
EVIDENCE_DIR=ROOT/'docs/V353_FULLFLOW_CLOSURE/evidence'
FULL_FLOW='tests/test_v353_full_flow_gate.py'
GATE_TESTS={
    'G01':'tests/test_v349_g01_action_ingress.py',
    'G02':'tests/test_v350_g02_hello.py',
    'G03':'tests/test_v351_g03_recipient.py',
    'G04':'tests/test_v352_g04_phy_fifo_cca.py',
}


def _read():
    data=json.loads(MANIFEST.read_text(encoding='utf-8'))
    return data


def _check_fingerprints(gate):
    items=gate.get('locked_sha256') or {}
    if not items:
        raise ValueError(f'{gate["id"]} missing reviewed code SHA256 manifest')
    for relative,expected in items.items():
        path=(ROOT/relative).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f'{gate["id"]} missing/unsafe source: {relative}')
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=expected:
            raise ValueError(f'{gate["id"]} SOURCE_CHANGED: {relative}; re-open then re-test and re-seal')


def _run_tests(test_path,tag):
    path=(ROOT/test_path).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f'{tag} missing approved test: {test_path}')
    env=os.environ.copy()
    env['PYTHONPATH']=str(ROOT/'research/zhang_xue/src')+os.pathsep+str(ROOT)
    cmd=[sys.executable,'-m','pytest','-q',test_path]
    print(f'[{tag}] fresh process: {" ".join(cmd)}',flush=True)
    result=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True)
    tail='\n'.join((result.stdout+'\n'+result.stderr).splitlines()[-45:])
    print(f'[{tag}] exit_code={result.returncode}\n{tail}',flush=True)
    return {'stage':tag,'command':cmd,'exit_code':result.returncode,'tail':tail}


def validate_request(data,gate_id):
    found=[g for g in data['gates'] if g['id']==gate_id]
    if not found:
        raise ValueError(f'UNKNOWN_GATE {gate_id}')
    gate=found[0]
    # Audit is strictly ordered. Never close a later gate with an earlier
    # gate still PENDING, CANDIDATE or REOPENED, or during a known regression.
    for prior in data['gates']:
        if prior['id']==gate_id:
            break
        if prior['status']!='LOCKED_CPU':
            raise ValueError(f'{gate_id} BLOCKED_BY_PREVIOUS_GATE {prior["id"]}={prior["status"]}')
    # Downstream reopened gates are EXPECTED after a shared-source edit.
    # Block only unresolved *upstream* gates (checked above), so one can
    # re-close G02, then G03, then G04 in dependency order.
    if gate['status'] not in ('CANDIDATE_CPU','LOCKED_CPU'):
        raise ValueError(f'{gate_id} NOT_READY status={gate["status"]}; review, produce SHA and mark CANDIDATE_CPU first')
    _check_fingerprints(gate)
    # For future G05+, a reviewed test must be declared in the gate manifest;
    # refusing to invent/deduce test filenames is intentional fail-closed.
    test=gate.get('closure_test') or GATE_TESTS.get(gate_id)
    if not test:
        raise ValueError(f'{gate_id} no reviewed closure_test; cannot close without a gate regression')
    path=(ROOT/test).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f'{gate_id} missing closure test {test}')
    # V361: G12 is explicitly a GPU-parity + long-run gate. The generic
    # closure only runs CPU tests and writes CUDA_parity='NOT_TESTED'. It MUST
    # never produce LOCKED_CPU for G12, even when CPU 1024env/B2048/U4 passes.
    # A future CUDA-capable release must introduce a separate GPU-verified
    # closure path with real device evidence before sealing G12.
    if gate_id == 'G12':
        raise ValueError('G12_GPU_REQUIRED: CPU-only closure cannot certify CUDA parity, '
                         '500k replay or 20k training; keep G12 PENDING')
    return gate,test


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate',required=True,help='G01 through G12')
    parser.add_argument('--evidence-dir',type=Path,default=EVIDENCE_DIR)
    args=parser.parse_args()
    data=_read()
    gate,test=validate_request(data,args.gate)
    # Every currently locked gate must still match its exact reviewed files.
    # A pending candidate is checked above but must not be verified as locked.
    for existing in data['gates']:
        if existing['status']=='LOCKED_CPU':
            _check_fingerprints(existing)
    attempts=[]
    attempts.append(_run_tests(test,'LOCAL_GATE'))
    # NEVER skip the fresh end-to-end run; separate process to isolate state.
    if attempts[0]['exit_code']==0:
        attempts.append(_run_tests(FULL_FLOW,'FROM_RESET_TO_REWARD_REPLAY_RESET'))
    success=(len(attempts)==2 and all(t['exit_code']==0 for t in attempts))
    report={
      'gate':args.gate,
      'utc':datetime.now(timezone.utc).isoformat(),
      'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
      'result':'PASS_FULLFLOW_CPU' if success else 'FAIL_DO_NOT_LOCK',
      'from_reset_fresh_process':success,
      'device':'cpu',
      'CUDA_parity':'NOT_TESTED',
      'long_training_20k':'NOT_TESTED',
      'exact_locked_source_sha256':dict(gate['locked_sha256']),
      'fullflow_test_sha256':hashlib.sha256((ROOT/FULL_FLOW).read_bytes()).hexdigest(),
      'steps':attempts,
      'limitations':'Short deterministic CPU integration, not 20K training or packet-for-packet SimPy/CUDA parity',
    }
    if not success:
        # An existing lock MUST NOT remain green after its actual full-flow
        # regression failed. Do not silently preserve stale prior evidence.
        # A not-yet-locked candidate remains unapproved.
        old=gate['status']
        if old=='LOCKED_CPU':
            gate['status']='REOPENED'
            gate['reopen_reason']='Fresh gate/whole-flow regression FAILED; investigate captured stage before any re-lock.'
        gate['last_failed_fullflow_attempt']={
            'utc':report['utc'],
            'failed_stage':attempts[-1]['stage'],
            'exit_code':attempts[-1]['exit_code'],
        }
        MANIFEST.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(f'{args.gate} FAIL_DO_NOT_LOCK: {old} -> {gate["status"]}; '
              'reproduce, fix, restart entire validation before re-sealing',file=sys.stderr)
        raise SystemExit(2)
    # Only now may a reviewed candidate change to LOCKED_CPU.
    path=args.evidence_dir.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Evidence must be inside this repository')
    path.mkdir(parents=True,exist_ok=True)
    evidence=path/f'{args.gate}.json'
    # Add attestation, never modify source hashes. Every invocation runs anew.
    gate['status']='LOCKED_CPU'
    gate['last_fullflow_cpu_attestation']={
        'evidence_file':str(evidence.relative_to(ROOT)),
        'result':'PASS_FULLFLOW_CPU',
        'fullflow_test_sha256':report['fullflow_test_sha256'],
        'verified_source_sha256':hashlib.sha256(json.dumps(gate['locked_sha256'],sort_keys=True).encode()).hexdigest(),
        'verified_utc':report['utc'],
    }
    evidence.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    MANIFEST.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'{args.gate} LOCKED_CPU with newly-run end-to-end proof: {evidence.relative_to(ROOT)}',flush=True)


if __name__=='__main__':
    main()
