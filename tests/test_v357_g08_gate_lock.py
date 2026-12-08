"""G08: freeze new mission reward semantics and independently rerun full flow."""
from pathlib import Path
import hashlib
import json

from scripts.audit.verify_fullflow_attestations_v353 import verify_all

ROOT=Path(__file__).resolve().parents[1]


def test_g08_zhang_reward_world_source_and_fullflow_are_sealed():
    d=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    gate=next(g for g in d['gates'] if g['id']=='G08')
    assert gate['status']=='LOCKED_CPU'
    for f in (
        'scripts/gpu/radio_listen_world_v345.py',
        'scripts/gpu/train_joint_radio_v345.py',
        'research/zhang_xue/src/zhang_xue/gpu/mission_v288.py',
        'research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py',
        'tests/test_v357_g08_zhang_reward_v345.py',
        'tests/test_v357_g08_source_gate.py',
        'tests/test_v353_full_flow_gate.py',
    ):
        assert gate['locked_sha256'][f]==hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    ok,messages=verify_all(d)
    assert ok,messages


def test_all_previous_gate_sha_now_protect_the_zhang_reward_dependency():
    d=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    path='scripts/gpu/radio_listen_world_v345.py'
    expected=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    for g in d['gates'][:8]:
        assert g['status']=='LOCKED_CPU',g['id']
        assert g['locked_sha256'][path]==expected,g['id']
