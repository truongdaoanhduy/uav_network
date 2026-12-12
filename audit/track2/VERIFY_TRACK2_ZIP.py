#!/usr/bin/env python3
"""Independent V394 Track2 ZIP verifier, checks all source hashes/31 statuses/111+21."""
from __future__ import annotations
from pathlib import Path
import ast,hashlib,json,re,sys,zipfile

def verify(path:Path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None,'ZIP CRC failed'
        names=z.namelist();known=set(names)
        assert len(names)==len(known),'duplicate ZIP filenames'
        lines=z.read('SOURCE_SHA256_MANIFEST.txt').decode().splitlines()
        assert len(lines)==len(names)-1
        for line in lines:
            sha,name=line.split('  ',1)
            assert name in known and hashlib.sha256(z.read(name)).hexdigest()==sha,name
        meta=json.loads(z.read('RELEASE_METADATA.json'))
        assert meta['cpu_selected_regression']=='501 passed, 144 subtests passed'
        assert meta['cuda_parity_verified'] is False and not meta['gpu_training_executed']
        assert meta['production_routing']=='neighbor82 (no production DSDV)'
        assert not meta['full_repo_all_tests_pass_claimed']
        records=json.loads(z.read('audit/track2/TRACK2_31_STATUS_AFTER_CPU.json'))
        assert [r['id'] for r in records]==[f'T2-{i:02d}' for i in range(1,32)]
        orig=z.read('audit/track2/reference_input/track2_adjudicated.md').decode()
        flags={r['status'] for r in records}
        assert flags=={'CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED',
            'PARTIAL_CPU_VERIFIED_OPEN','CANONICAL_AND_LEGACY_CPU_PATCHED',
            'REJECTED_NO_CODE_CHANGE'}
        for r in records:
            assert r['original_adjudication_row_unmodified'] in orig,r['id']
            assert all(p in known for p in r['evidence_files']),r['id']
        assert [r['id'] for r in records if r['status']=='REJECTED_NO_CODE_CHANGE']==['T2-21','T2-31']
        old_master=json.loads(z.read('audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.json'))
        old_21=json.loads(z.read('audit/track1/TRACK1_21_STATUS_AFTER_CPU.json'))
        assert len(old_master)==111 and len(old_21)==21
        for r in old_21:
            assert all(p in known for p in r['source_paths']+r['evidence']+[r['original_audit_record']]),r['id']
        old_evidence=json.loads(z.read('audit/master_domains_1_to_5/EVIDENCE_VERIFICATION_111.json'))
        assert len(old_evidence['unique_evidence_files'])==106
        for n,d in old_evidence['unique_evidence_files'].items():
            assert hashlib.sha256(z.read(n)).hexdigest()==d['sha256'],n
        upstream=[p for p in known if p.startswith('third_party/UavNetSim/')]
        assert len(upstream)==136,len(upstream)
        notebook=json.loads(z.read('notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb'))
        assert len(notebook['cells'])==13
        for c in notebook['cells']:
            if c['cell_type']=='code':ast.parse(''.join(c['source']))
        paths=z.read('SOURCE_GIT_TRACKED_PATHS.txt').decode().splitlines()
        assert len(paths)==meta['git_tracked_regular_files_included']
        assert set(paths).issubset(known)
        for f in ('baselines_clean/zero_drift_adam_fp32.py',
                  'tests/test_v395_track2_optimizer_and_ctde_oracles.py',
                  'tests/test_v395_track2_algorithm_contracts.py',
                  'tests/test_v395_track2_legacy_hybrid_regressions.py',
                  'audit/track2/TRACK2_ALL_31_DETAILED_REPORT_VI.md'):
            assert f in known,f
        selected=z.read('audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log').decode()
        assert '501 passed, 144 subtests passed' in selected
        for algo in ('matd3','masac'):
            smoke=z.read(f'audit/track2/REAL_NEIGHBOR82_{algo}_MASKED_OPTIMIZER_CPU_SMOKE.log').decode()
            assert '"total_updates": 4' in smoke
        expected_hash=meta['source_track2_adjudication_sha256']
        assert hashlib.sha256(z.read('audit/track2/reference_input/track2_adjudicated.md')).hexdigest()==expected_hash
        original_user_zip=z.read('audit/track3/reference_input/V394_GPU_2xT4_FP32_MATD3_MASAC_AND_REMAINING21_FIXES_20261211.zip')
        assert hashlib.sha256(original_user_zip).hexdigest()=='c835de998fe5e92a0244c48ffc1d4e5aee2311bc2bac625a6ce95ceb307672a9'
    print('V394_TRACK2_FULL_ZIP_PASS',path.name,'entries',len(names),'git_tracked',len(paths),
          'track2_issues',len(records),'D1_D5_issues',len(old_master),'Track1_issues',len(old_21),
          'historical_evidence',106,'upstream_files',len(upstream),'notebook_cells',13)

if __name__=='__main__':
    verify(Path(sys.argv[1]))
