"""G02 SHA seal must detect edits to HELLO RX/TX paths or tests."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
CHECK=ROOT/'scripts/audit/verify_gate_locks_v349.py'
MANIFEST=ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json'




def test_g02_detects_tampered_mac_fingerprint(tmp_path):
    data=json.loads(MANIFEST.read_text())
    gate=next(g for g in data['gates'] if g['id']=='G02')
    gate['locked_sha256']['research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py']='0'*64
    corrupt=tmp_path/'g02_bad_sha.json'
    corrupt.write_text(json.dumps(data))
    result=subprocess.run([sys.executable,str(CHECK),'--gate','G02','--manifest',str(corrupt)],capture_output=True,text=True)
    assert result.returncode!=0
    assert 'G02 LOCK_VIOLATION' in result.stdout
