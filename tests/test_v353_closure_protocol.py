"""Only protocol checks, no costly suites: fail closed for missing or stale gate."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import pytest
from scripts.audit.close_gate_v353 import _read, validate_request




def test_pending_gate_cannot_be_closed_without_proof():
    data=_read()
    pending=next(g['id'] for g in data['gates'] if g['status']=='PENDING')
    with pytest.raises(ValueError,match='NOT_READY'):
        validate_request(data,pending)


def test_sha_tamper_is_rejected_before_running_any_tests():
    data=copy.deepcopy(_read())
    g=next(x for x in data['gates'] if x['id']=='G04')
    f=next(iter(g['locked_sha256']))
    g['locked_sha256'][f]='0'*64
    with pytest.raises(ValueError,match='SOURCE_CHANGED'):
        validate_request(data,'G04')


def test_candidate_without_reviewed_gate_test_fails_closed():
    data=copy.deepcopy(_read())
    g=next(x for x in data['gates'] if x['status']=='PENDING')
    g['status']='CANDIDATE_CPU'
    g['locked_sha256']={'scripts/gpu/recipient_world_v341.py':next(
        x for x in data['gates'] if x['id']=='G03')['locked_sha256']['scripts/gpu/recipient_world_v341.py']}
    with pytest.raises(ValueError,match='no reviewed closure_test'):
        validate_request(data,g['id'])








def test_attestation_verification_rejects_a_faked_fullflow_pass():
    from scripts.audit.verify_fullflow_attestations_v353 import verify_all
    data=copy.deepcopy(_read())
    g=next(x for x in data['gates'] if x['id']=='G04')
    g['last_fullflow_cpu_attestation']['fullflow_test_sha256']='0'*64
    valid,messages=verify_all(data)
    assert not valid
    assert any('G04 INVALID_FULLFLOW_PROOF' in msg for msg in messages)


def test_future_gate_cannot_skip_preceding_pending_gate():
    data=copy.deepcopy(_read())
    pending=[x for x in data['gates'] if x['status']=='PENDING']
    if len(pending)<2:pytest.skip('No later pending gate remains to verify order')
    prior,later=pending[0],pending[1]
    later['status']='CANDIDATE_CPU'
    with pytest.raises(ValueError,match=f'BLOCKED_BY_PREVIOUS_GATE {prior["id"]}'):
        validate_request(data,later['id'])


def test_future_gate_cannot_close_with_unresolved_reopened_dependency():
    data=copy.deepcopy(_read())
    current=next(x for x in data['gates'] if x['id']=='G04')
    prior=next(x for x in data['gates'] if x['id']=='G02')
    prior['status']='REOPENED'
    with pytest.raises(ValueError,match='BLOCKED_BY_PREVIOUS_GATE G02'):
        validate_request(data,'G04')
