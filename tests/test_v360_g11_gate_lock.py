"""G11 source contract and fresh full-flow seal guard."""
from pathlib import Path
import json
import hashlib
from scripts.audit.verify_fullflow_attestations_v353 import verify_all

ROOT=Path(__file__).resolve().parents[1]


def test_g11_hybrid_replay_reward_td3_sources_sha_protected_and_fullflow():
    d=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    g=next(g for g in d['gates'] if g['id']=='G11')
    assert g['status']=='LOCKED_CPU'
    for name in (
        'uav_network/algorithms/baselines/hybrid_matd3_v344.py',
        'scripts/gpu/train_joint_radio_v345.py',
        'scripts/gpu/radio_listen_world_v345.py',
        'tests/test_v360_g11_matd3_oracles.py',
        'tests/test_v360_g11_source_gate.py',
    ):
        assert g['locked_sha256'][name]==hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    ok,msg=verify_all(d)
    assert ok,msg


def test_all_prior_gate_shas_track_same_actual_matd3_actor_source():
    d=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    actor='uav_network/algorithms/baselines/hybrid_matd3_v344.py'
    expected=hashlib.sha256((ROOT/actor).read_bytes()).hexdigest()
    assert [g['status'] for g in d['gates'][:11]]==['LOCKED_CPU']*11
    assert d['gates'][11]['status']=='PENDING'
    for g in d['gates'][:11]:
        assert g['locked_sha256'][actor]==expected,g['id']
