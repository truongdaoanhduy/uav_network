from pathlib import Path
import hashlib
import json
from scripts.maintenance import check_project_policy as policy
from scripts.maintenance.legacy_line_debt_v420 import recorded_legacy_line_debt


def test_historical_exception_is_limited_to_exact_unchanged_bytes_and_full_scope():
    name='audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md'
    payload=(policy.ROOT/name).read_bytes()
    assert recorded_legacy_line_debt(policy.ROOT,name,payload)
    assert not recorded_legacy_line_debt(policy.ROOT,name,payload+b'\nchanged')
    assert not any('exceeds' in s for s in policy.violations(name,full=True))
    assert any('exceeds' in s for s in policy.violations(name,full=False))


def test_new_oversized_source_is_still_rejected_in_full_scope(tmp_path,monkeypatch):
    monkeypatch.setattr(policy,'ROOT',tmp_path)
    (tmp_path/'new.py').write_text('pass\n'*501)
    assert any('exceeds' in s for s in policy.violations('new.py',full=True))


def test_immutable_historical_heavy_log_is_separate_from_new_artifacts(tmp_path,monkeypatch):
    # Test the actual policy with public synthetic bytes; private audit logs
    # need not be copied to GPU machines to exercise the inventory contract.
    monkeypatch.setattr(policy,'ROOT',tmp_path)
    name='audit/domain4/FULL_COLLECT_ONLY.log'
    payload=b'public synthetic audit fixture\n'*10000
    log=tmp_path/name
    log.parent.mkdir(parents=True)
    log.write_bytes(payload)
    inventory=tmp_path/'configs/governance/legacy_artifact_debt_v420.json'
    inventory.parent.mkdir(parents=True)
    inventory.write_text(json.dumps({
        'schema':'V420_IMMUTABLE_LEGACY_ARTIFACT_DEBT_1',
        'entries':{name:{'reason':'reviewed historical fixture',
                         'bytes':len(payload),
                         'sha256':hashlib.sha256(payload).hexdigest()}},
    }))
    assert not any('generated/heavy' in s for s in policy.violations(name,full=True))
    assert any('generated/heavy' in s for s in policy.violations(name,full=False))
    log.write_bytes(payload+b'changed')
    assert any('generated/heavy' in s for s in policy.violations(name,full=True))


def test_new_heavy_log_cannot_use_a_historical_exception(tmp_path,monkeypatch):
    monkeypatch.setattr(policy,'ROOT',tmp_path)
    (tmp_path/'new.log').write_bytes(b'x'*250001)
    assert any('generated/heavy' in s for s in policy.violations('new.log',full=True))
