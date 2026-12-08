"""G03 audit lock must detect modification of the recipient resolver/queue."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
CHECK=ROOT/'scripts/audit/verify_gate_locks_v349.py'
MANIFEST=ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json'


def test_g03_action_resolver_and_tests_are_sha_sealed():
    result=subprocess.run([sys.executable,str(CHECK),'--gate','G03'],capture_output=True,text=True)
    assert result.returncode==0, result.stdout+result.stderr
    assert 'G03 VERIFIED research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py' in result.stdout
    assert 'G03 VERIFIED tests/test_v351_g03_recipient.py' in result.stdout


def test_g03_lock_rejects_incorrect_recipient_resolver_hash(tmp_path):
    data=json.loads(MANIFEST.read_text())
    gate=next(g for g in data['gates'] if g['id']=='G03')
    gate['locked_sha256']['research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py']='0'*64
    path=tmp_path/'g03_corrupted.json'
    path.write_text(json.dumps(data))
    result=subprocess.run([sys.executable,str(CHECK),'--gate','G03','--manifest',str(path)],capture_output=True,text=True)
    assert result.returncode!=0
    assert 'G03 LOCK_VIOLATION' in result.stdout
