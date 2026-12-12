"""Verify the entire original 111 issue index and archived evidence files.

Run from the extracted repository root: python audit/master_domains_1_to_5/VERIFY_111_EVIDENCE.py
Optionally pass a ZIP file path as the first argument to audit its SHA256
per-entry manifest and all tracked source files.
"""
from __future__ import annotations
import collections,csv,hashlib,json,pathlib,sys,zipfile
ROOT=pathlib.Path(__file__).resolve().parents[2]
MASTER=ROOT/'audit/master_domains_1_to_5'
EXPECTED={'CPU_PASS':90,'PARTIAL_CPU_PASS':15,'DEFERRED':4,'REJECTED_CONFLICT':1,'NOT_REPRODUCED':1}

def main(zip_path:str|None=None):
    original=list(csv.DictReader((MASTER/'ORIGINAL_111_UNMODIFIED.csv').open(encoding='utf-8-sig')))
    rows=json.loads((MASTER/'MASTER_111_ISSUES_FULL.json').read_text())
    counts=collections.Counter(r['normalized_status'] for r in rows)
    assert len(original)==len(rows)==111
    assert len(set(r['bug_id'] for r in rows))==111
    assert {r['bug_id'] for r in original}=={r['bug_id'] for r in rows}
    assert counts==EXPECTED,(counts,EXPECTED)
    assert sum(bool(r['reason_remaining_or_not_applied']) for r in rows)==21
    source_files=set()
    for r in rows:
        for k in ('source_report','source_plan','source_status_record'):
            assert (ROOT/r[k]).is_file(),(r['bug_id'],r[k])
            source_files.add(r[k])
        for name in r['evidence_paths']:
            assert (ROOT/name).is_file(),(r['bug_id'],name)
            source_files.add(name)
    proof=json.loads((MASTER/'EVIDENCE_VERIFICATION_111.json').read_text())
    assert not proof['log_references_missing']
    for name,detail in proof['unique_evidence_files'].items():
        p=ROOT/name
        assert p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest()==detail['sha256']
    for n,cnt in ((1,22),(2,21),(3,21),(4,20),(5,27)):
        assert sum(r['domain']==n for r in rows)==cnt
    assert sum(1 for x in (MASTER/'MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md').read_text().splitlines() if x.startswith('### D') and ' — ' in x)==111
    if zip_path:
        with zipfile.ZipFile(zip_path) as z:
            assert z.testzip() is None
            names=set(z.namelist())
            assert 'SOURCE_SHA256_MANIFEST.txt' in names
            for l in z.read('SOURCE_SHA256_MANIFEST.txt').decode().splitlines():
                sha,name=l.split('  ',1)
                assert name in names
                assert hashlib.sha256(z.read(name)).hexdigest()==sha,name
            for k in ('README.md','setup.sh','pyproject.toml','requirements.txt',
                      '.github/workflows/project-governance.yml',
                      'uav_network/algorithms/checkpoints/__init__.py',
                      'third_party/UavNetSim/main.py',
                      'audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md',
                      'audit/master_domains_1_to_5/UNRESOLVED_21_ROOT_CAUSE_WHY_NOT_FIXED_VI.md'):
                assert k in names,k
            assert source_files <= names,sorted(source_files-names)
            assert len(json.loads(z.read('audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.json')))==111
            print('ARCHIVE_CRC_AND_SHA256_PASS',len(names),'entries')
    print('MASTER_111_PASS: IDs',len(rows),'OPEN_REASON',21,'COUNTS',dict(counts),
          'CHECKED_EVIDENCE_FILES',len(proof['unique_evidence_files']))

if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else None)
