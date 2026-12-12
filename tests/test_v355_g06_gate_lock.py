"""G06 SHA and attestation guard, run after successful close_gate_v353."""
import hashlib
import json
from pathlib import Path
from scripts.audit.verify_fullflow_attestations_v353 import verify_all

ROOT=Path(__file__).resolve().parents[1]


def test_g06_sha_lock_has_matched_routing_and_real_source():
    doc=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    g=next(g for g in doc['gates'] if g['id']=='G06')
    assert g['status']=='LOCKED_CPU'
    for fname in (
        'research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py',
        'third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py',
        'tests/test_v355_g06_dsdv_oracle.py',
        'tests/test_v355_g06_source_gate.py',
    ):
        assert g['locked_sha256'][fname]==hashlib.sha256((ROOT/fname).read_bytes()).hexdigest()
    ok,messages=verify_all(doc)
    assert ok,messages
