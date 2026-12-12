"""G10 source/ABI fingerprint and independently run full-flow validation."""
from pathlib import Path
import hashlib
import json

from scripts.audit.verify_fullflow_attestations_v353 import verify_all

ROOT=Path(__file__).resolve().parents[1]


def test_g10_production_observation_and_critic_inputs_sha_sealed_with_fullflow():
    manifest=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    gate=next(g for g in manifest['gates'] if g['id']=='G10')
    assert gate['status']=='LOCKED_CPU'
    for filename in (
        'scripts/gpu/network_peer_observation_v347.py',
        'scripts/gpu/network_peer_observation_v339.py',
        'scripts/gpu/train_joint_radio_v345.py',
        'scripts/gpu/recipient_world_v341.py',
        'research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py',
        'research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py',
        'uav_network/algorithms/baselines/hybrid_matd3_v344.py',
        'tests/test_v359_g10_actor95_privacy.py',
        'tests/test_v359_g10_source_gate.py',
    ):
        assert gate['locked_sha256'][filename]==hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()
    ok,detail=verify_all(manifest)
    assert ok,detail


def test_g10_fingerprint_is_not_accidental_g09_replacement():
    manifest=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    assert [g['status'] for g in manifest['gates'][:10]]==['LOCKED_CPU']*10
    assert all(g['status']=='PENDING' for g in manifest['gates'][10:])
