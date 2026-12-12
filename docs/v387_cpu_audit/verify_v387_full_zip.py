#!/usr/bin/env python3
"""Verify fully self-contained V387 ZIP: SHA256 per member, original audit, source."""
from __future__ import annotations
import csv,hashlib,io,json,sys
from pathlib import Path
from zipfile import ZipFile


def verify(path:Path):
    root='V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/'
    with ZipFile(path) as z:
        assert z.testzip() is None
        names=z.namelist(); assert len(names)==len(set(names))
        info=json.loads(z.read(root+'BUILD_INFO.json'))
        assert info['baseline_v386']=='46660f358b8f4c9e66582015c936a8feddd9c839'
        assert info['uavnetsim_pin']=='c2703f24eb58cdb557a5f67ded5c7b0368a964ed'
        raw=z.read(root+'INPUT_ORIGINAL_V386_97_ISSUE_AUDIT.zip')
        assert hashlib.sha256(raw).hexdigest()==info['input_audit_zip_sha256']
        with ZipFile(io.BytesIO(raw)) as original:
            assert original.testzip() is None
            assert len(original.namelist())==34
        matrix='SOURCE/docs/v387_cpu_audit/97_ISSUE_V387_EVIDENCE_ADJUDICATION.csv'
        issue_rows=list(csv.DictReader(io.StringIO(z.read(root+matrix).decode('utf-8-sig'))))
        assert len(issue_rows)==97 and len({r['Issue_ID'] for r in issue_rows})==97
        manifest=z.read(root+'SHA256_MANIFEST.tsv').decode().splitlines()
        assert len(manifest)==len(names)
        for line in manifest[1:]:
            digest,num,path_in=line.split('\t',2)
            content=z.read(root+path_in)
            assert len(content)==int(num),path_in
            assert hashlib.sha256(content).hexdigest()==digest,path_in
        for required in (
            'SOURCE/tests/test_v387_x5_c02_discovery_latch.py',
            'SOURCE/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py',
            'SOURCE/scripts/gpu/gcs_information_gain_v387.py',
            'SOURCE/docs/v387_cpu_audit/CPU_EVIDENCE/033_full_cpu_regression_v387_FINAL.log',
            'SOURCE/third_party/UavNetSim/phy/a2a.py',
        ):
            assert root+required in names,required
        assert any('UPSTREAM_PIN_OBJECTS/' in n for n in names)
        result=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            bytes=path.stat().st_size,files=len(names),commit=info['commit'],
            uavnetsim_pin=info['uavnetsim_pin'],claims=len(issue_rows))
        assert result['bytes']<45*1024*1024
        return result


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
