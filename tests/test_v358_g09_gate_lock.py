"""G09 sealed CPU energy source tests and independent fullflow proof."""
import hashlib
import json
from pathlib import Path
from scripts.audit.verify_fullflow_attestations_v353 import verify_all

ROOT=Path(__file__).resolve().parents[1]


def test_g09_energy_model_sources_are_sha_locked_with_fresh_fullflow():
    d=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    g=next(x for x in d['gates'] if x['id']=='G09')
    assert g['status']=='LOCKED_CPU'
    for f in (
        'scripts/gpu/radio_listen_world_v345.py',
        'research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py',
        'research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py',
        'research/zhang_xue/src/zhang_xue/gpu/kernels/hello_power_v337.py',
        'research/zhang_xue/src/zhang_xue/gpu/kernels/data_power_v343.py',
        'research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py',
        'tests/test_v358_g09_energy_conservation.py',
        'tests/test_v358_g09_source_gate.py',
    ):
        assert g['locked_sha256'][f]==hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    ok,msg=verify_all(d)
    assert ok,msg


def test_all_previous_gate_shas_include_new_actual_radio_world():
    d=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    f='scripts/gpu/radio_listen_world_v345.py'
    sha=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    for g in d['gates'][:9]:
        assert g['status']=='LOCKED_CPU',g['id']
        assert g['locked_sha256'][f]==sha,g['id']
