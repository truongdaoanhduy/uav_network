"""The gate lock checker itself must catch accidental changes, not just print PASS."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
CHECK=ROOT/'scripts/audit/verify_gate_locks_v349.py'
MANIFEST=ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json'


def test_locked_gate01_has_current_exact_fingerprints():
    result=subprocess.run([sys.executable,str(CHECK),'--gate','G01'],capture_output=True,text=True)
    assert result.returncode==0, result.stdout+result.stderr
    assert 'G01 VERIFIED scripts/gpu/data_power_world_v343.py' in result.stdout


def test_gate_lock_fails_closed_when_a_fingerprint_is_tampered(tmp_path):
    data=json.loads(MANIFEST.read_text())
    data['gates'][0]['locked_sha256']['scripts/gpu/data_power_world_v343.py']='0'*64
    corrupt=tmp_path/'tampered_manifest.json'
    corrupt.write_text(json.dumps(data))
    result=subprocess.run([sys.executable,str(CHECK),'--gate','G01','--manifest',str(corrupt)],
                          capture_output=True,text=True)
    assert result.returncode != 0
    assert 'LOCK_VIOLATION' in result.stdout
