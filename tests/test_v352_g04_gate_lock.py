"""G04 SHA lock: the PHY source + original mathematical evidence cannot drift."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
CHECK=ROOT/'scripts/audit/verify_gate_locks_v349.py'
MANIFEST=ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json'


def test_g04_phy_math_and_mac_sources_are_sha_sealed():
    r=subprocess.run([sys.executable,str(CHECK),'--gate','G04'],capture_output=True,text=True)
    assert r.returncode==0,r.stdout+r.stderr
    assert 'G04 VERIFIED research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py' in r.stdout
    assert 'G04 VERIFIED tests/test_v352_g04_phy_fifo_cca.py' in r.stdout


def test_g04_fail_closed_when_cca_source_hash_is_tampered(tmp_path):
    d=json.loads(MANIFEST.read_text())
    g=next(g for g in d['gates'] if g['id']=='G04')
    g['locked_sha256']['research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py']='0'*64
    bad=tmp_path/'g04_bad.json'
    bad.write_text(json.dumps(d))
    r=subprocess.run([sys.executable,str(CHECK),'--gate','G04','--manifest',str(bad)],capture_output=True,text=True)
    assert r.returncode != 0
    assert 'G04 LOCK_VIOLATION' in r.stdout


def test_g02_and_g03_have_revalidated_shared_mac_hash():
    d=json.loads(MANIFEST.read_text())
    mac='research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py'
    g02,g03,g04=(next(g for g in d['gates'] if g['id']==name) for name in ('G02','G03','G04'))
    assert g02['status']==g03['status']==g04['status']=='LOCKED_CPU'
    assert g02['locked_sha256'][mac]==g03['locked_sha256'][mac]==g04['locked_sha256'][mac]
