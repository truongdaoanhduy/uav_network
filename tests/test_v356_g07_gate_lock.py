"""G07 SHA seal+full-flow attestation must agree after successful closure."""
import hashlib
import json
from pathlib import Path
from scripts.audit.verify_fullflow_attestations_v353 import verify_all

ROOT=Path(__file__).resolve().parents[1]


def test_g07_ack_ds_aoi_source_sha_and_fresh_fullflow_attestation():
    doc=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    gate=next(g for g in doc['gates'] if g['id']=='G07')
    assert gate['status']=='LOCKED_CPU'
    for name in (
        'research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py',
        'research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py',
        'tests/test_v356_g07_ack_expiry.py',
        'tests/test_v356_g07_gcs_aoi.py',
        'tests/test_v356_g07_source_gate.py',
    ):
        assert gate['locked_sha256'][name]==hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    ok,msg=verify_all(doc)
    assert ok,msg
