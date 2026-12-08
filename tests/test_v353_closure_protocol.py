"""Only protocol checks, no costly suites: fail closed for missing or stale gate."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import pytest
from scripts.audit.close_gate_v353 import _read, validate_request


def test_each_locked_gate_has_a_real_reviewed_gate_test():
    data=_read()
    for id in ('G01','G02','G03','G04'):
        gate,test=validate_request(data,id)
        assert gate['status']=='LOCKED_CPU'
        assert test.endswith('.py')


def test_pending_gate_cannot_be_closed_without_proof():
    with pytest.raises(ValueError,match='NOT_READY'):
        validate_request(_read(),'G05')


def test_sha_tamper_is_rejected_before_running_any_tests():
    data=copy.deepcopy(_read())
    g=next(x for x in data['gates'] if x['id']=='G04')
    f=next(iter(g['locked_sha256']))
    g['locked_sha256'][f]='0'*64
    with pytest.raises(ValueError,match='SOURCE_CHANGED'):
        validate_request(data,'G04')


def test_candidate_without_reviewed_gate_test_fails_closed():
    data=copy.deepcopy(_read())
    g=next(x for x in data['gates'] if x['id']=='G05')
    g['status']='CANDIDATE_CPU'
    g['locked_sha256']={'scripts/gpu/recipient_world_v341.py':next(
        x for x in data['gates'] if x['id']=='G03')['locked_sha256']['scripts/gpu/recipient_world_v341.py']}
    with pytest.raises(ValueError,match='no reviewed closure_test'):
        validate_request(data,'G05')


def test_failed_fullflow_for_previous_lock_must_reopen_gate(monkeypatch,tmp_path):
    """Simulate a broken whole-flow result without actually running a suite."""
    import sys
    from scripts.audit import close_gate_v353 as closure
    data=copy.deepcopy(_read())
    g=next(x for x in data['gates'] if x['id']=='G04')
    assert g['status']=='LOCKED_CPU'
    manifest=tmp_path/'gates.json'
    manifest.write_text(json.dumps(data))
    monkeypatch.setattr(closure,'MANIFEST',manifest)
    monkeypatch.setattr(sys,'argv',['close_gate_v353.py','--gate','G04'])
    sequence=[]
    def fail_second(test_path,tag):
        sequence.append(tag)
        return {'stage':tag,'command':[], 'exit_code':0 if tag=='LOCAL_GATE' else 1,
                'tail':'mocked failure marker; do not write PASS'}
    monkeypatch.setattr(closure,'_run_tests',fail_second)
    with pytest.raises(SystemExit) as err:
        closure.main()
    assert err.value.code==2
    assert sequence==['LOCAL_GATE','FROM_RESET_TO_REWARD_REPLAY_RESET']
    after=json.loads(manifest.read_text())
    g=next(x for x in after['gates'] if x['id']=='G04')
    assert g['status']=='REOPENED'
    assert g['last_failed_fullflow_attempt']['failed_stage']=='FROM_RESET_TO_REWARD_REPLAY_RESET'


def test_failed_fullflow_for_candidate_never_promotes_to_locked(monkeypatch,tmp_path):
    import sys
    from scripts.audit import close_gate_v353 as closure
    data=copy.deepcopy(_read())
    g=next(x for x in data['gates'] if x['id']=='G04')
    g['status']='CANDIDATE_CPU'
    manifest=tmp_path/'gates_candidate.json'
    manifest.write_text(json.dumps(data))
    monkeypatch.setattr(closure,'MANIFEST',manifest)
    monkeypatch.setattr(sys,'argv',['close_gate_v353.py','--gate','G04'])
    def failed_local(test_path,tag):
        return {'stage':tag,'command':[], 'exit_code':1,'tail':'mock fail'}
    monkeypatch.setattr(closure,'_run_tests',failed_local)
    with pytest.raises(SystemExit) as err:
        closure.main()
    assert err.value.code==2
    after=json.loads(manifest.read_text())
    assert next(x for x in after['gates'] if x['id']=='G04')['status']=='CANDIDATE_CPU'


def test_every_current_locked_gate_has_matching_fullflow_attestation():
    from scripts.audit.verify_fullflow_attestations_v353 import verify_all
    valid,messages=verify_all(_read())
    assert valid, messages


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
    g=next(x for x in data['gates'] if x['id']=='G06')
    g['status']='CANDIDATE_CPU'
    with pytest.raises(ValueError,match='BLOCKED_BY_PREVIOUS_GATE G05'):
        validate_request(data,'G06')


def test_future_gate_cannot_close_with_unresolved_reopened_dependency():
    data=copy.deepcopy(_read())
    current=next(x for x in data['gates'] if x['id']=='G04')
    prior=next(x for x in data['gates'] if x['id']=='G02')
    prior['status']='REOPENED'
    with pytest.raises(ValueError,match='BLOCKED_BY_PREVIOUS_GATE G02'):
        validate_request(data,'G04')
