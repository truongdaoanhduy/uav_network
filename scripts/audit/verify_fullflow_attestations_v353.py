#!/usr/bin/env python3
"""Check that EVERY LOCKED_CPU gate has its own fresh-from-reset proof.

Read-only; unlike close_gate_v353, this NEVER executes a test or changes state.
Cannot substitute for the mandatory full-flow execution at gate close time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json'
FULL_FLOW=ROOT/'tests/test_v353_full_flow_gate.py'
STAGES=('LOCAL_GATE','FROM_RESET_TO_REWARD_REPLAY_RESET')


def verify_all(data: dict, root: Path=ROOT) -> tuple[bool,list[str]]:
    messages=[]
    passing=True
    fullflow=root/'tests/test_v353_full_flow_gate.py'
    if not fullflow.is_file():
        return False,['MISSING_FULL_FLOW_TEST']
    expected_test=hashlib.sha256(fullflow.read_bytes()).hexdigest()
    for gate in data['gates']:
        name=gate['id']
        if gate['status']!='LOCKED_CPU':
            messages.append(f'{name} {gate["status"]} (not a closed gate)')
            continue
        try:
            meta=gate.get('last_fullflow_cpu_attestation')
            if not isinstance(meta,dict) or meta.get('result')!='PASS_FULLFLOW_CPU':
                raise ValueError('missing PASS_FULLFLOW_CPU attestation')
            filename=meta.get('evidence_file')
            if not isinstance(filename,str) or not filename:
                raise ValueError('missing evidence filename')
            path=(root/filename).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise ValueError('invalid or missing evidence file')
            proof=json.loads(path.read_text(encoding='utf-8'))
            if proof.get('gate')!=name or proof.get('result')!='PASS_FULLFLOW_CPU':
                raise ValueError('wrong gate or failed proof')
            if proof.get('from_reset_fresh_process') is not True:
                raise ValueError('no fresh reset evidence')
            if proof.get('device')!='cpu':
                raise ValueError('unexpected device')
            if proof.get('fullflow_test_sha256')!=expected_test or meta.get('fullflow_test_sha256')!=expected_test:
                raise ValueError('full-flow test has changed; revalidate every affected gate')
            if proof.get('exact_locked_source_sha256')!=gate.get('locked_sha256'):
                raise ValueError('lock SHA fingerprint changed after the full-flow was tested')
            if hashlib.sha256(json.dumps(gate['locked_sha256'],sort_keys=True).encode()).hexdigest()!=meta.get('verified_source_sha256'):
                raise ValueError('source fingerprint evidence mismatched')
            steps=proof.get('steps')
            if not isinstance(steps,list) or [a.get('stage') for a in steps]!=list(STAGES):
                raise ValueError('missing local gate or from-reset full flow stage')
            if any(a.get('exit_code')!=0 for a in steps):
                raise ValueError('failed test was included in PASS evidence')
            messages.append(f'{name} VALID PASS_FULLFLOW_CPU {filename}')
        except (ValueError,KeyError,TypeError,json.JSONDecodeError) as err:
            passing=False
            messages.append(f'{name} INVALID_FULLFLOW_PROOF: {err}')
    return passing,messages


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=MANIFEST)
    args=parser.parse_args()
    data=json.loads(args.manifest.read_text(encoding='utf-8'))
    ok,messages=verify_all(data)
    print('\n'.join(messages))
    raise SystemExit(0 if ok else 1)


if __name__=='__main__':
    main()
