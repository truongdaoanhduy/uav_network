#!/usr/bin/env python3
"""Standalone self-contained forensic verifier for final V394 all-tracks source ZIP.

Runs against an exact ZIP path, never trusts a file name/declared status alone;
checks every SHA256 and evidence file as well as original 2+1 documents.
"""
from __future__ import annotations
import ast,collections,hashlib,json,re,sys
from pathlib import Path
from zipfile import ZipFile

def sha(b:bytes)->str:return hashlib.sha256(b).hexdigest()
def verify(path:Path)->None:
    with ZipFile(path) as z:
        bad=z.testzip();assert bad is None,('ZIP_CRC_FAIL',bad)
        filenames=z.namelist();name_set=set(filenames)
        assert len(name_set)==len(filenames) and len(filenames)>4000
        manifest_lines=z.read('SOURCE_SHA256_MANIFEST.txt').decode().splitlines()
        assert len(manifest_lines)==len(filenames)-1,'manifest must cover every entry except self'
        seen=set()
        for line in manifest_lines:
            digest,name=line.split('  ',1)
            assert len(digest)==64 and name in name_set and name not in seen
            assert sha(z.read(name))==digest,('SHA_FAIL',name)
            seen.add(name)
        assert seen==name_set-{'SOURCE_SHA256_MANIFEST.txt'}
        meta=json.loads(z.read('RELEASE_METADATA.json'))
        assert meta['cuda_parity_verified'] is False and meta['gpu_training_executed'] is False
        assert meta['production_routing']=='neighbor82 (no production DSDV)'
        assert meta['full_repo_all_tests_pass_claimed'] is False
        assert meta['cpu_selected_regression']=='501 passed, 144 subtests passed'
        tracked=z.read('SOURCE_GIT_TRACKED_PATHS.txt').decode().splitlines()
        assert len(tracked)==meta['git_tracked_regular_files_included']
        assert len(tracked)==len(set(tracked)) and set(tracked).issubset(name_set)
        for n in ('V394_ALL_TRACKS_FROM_START_TO_FINISH_START_HERE.md',
                  'audit/end_to_end/BAO_CAO_DAY_DU_TU_DAU_DEN_CUOI_111_21_31_TRACK3_10_VI.md',
                  'audit/end_to_end/ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.csv',
                  'audit/end_to_end/ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.json',
                  'audit/end_to_end/UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json',
                  'audit/end_to_end/TRACK3_10_LIMITATIONS_WITH_EVIDENCE.json',
                  'audit/end_to_end/TRACK3_14_IMPLEMENTATION_FIXES_AND_EVIDENCE.json',
                  'audit/end_to_end/ENVIRONMENT_GPU_GATE_EVIDENCE.json',
                  'baselines_clean/zero_drift_adam_fp32.py',
                  'audit/track1/TRACK1_21_STATUS_AFTER_CPU.json',
                  'audit/track2/TRACK2_31_STATUS_AFTER_CPU.json',
                  'audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json',
                  'audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.json',
                  'audit/track3/reference_input/V394_GPU_2xT4_FP32_MATD3_MASAC_AND_REMAINING21_FIXES_20261211.zip',
                  'audit/end_to_end/original_user_input/adjudication/track1_adjudicated.md',
                  'audit/end_to_end/original_user_input/adjudication/track2_adjudicated.md',
                  'audit/end_to_end/original_user_input/adjudication/track3_adjudicated.md'):
            assert n in name_set,('MISSING',n)
        original_archive=z.read('audit/track3/reference_input/V394_GPU_2xT4_FP32_MATD3_MASAC_AND_REMAINING21_FIXES_20261211.zip')
        assert sha(original_archive)=='c835de998fe5e92a0244c48ffc1d4e5aee2311bc2bac625a6ce95ceb307672a9'
        import io
        with ZipFile(io.BytesIO(original_archive)) as o:
            assert o.testzip() is None
            originals=[n for n in o.namelist() if n.startswith(('adjudication/','discovery/','patches/')) and not n.endswith('/')]
            assert len(originals)==11,len(originals)
            for n in originals:
                actual=f'audit/end_to_end/original_user_input/{n}'
                assert z.read(actual)==o.read(n),('ORIGINAL_CHANGED',n)
        issues=json.loads(z.read('audit/end_to_end/ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.json'))
        unique=json.loads(z.read('audit/end_to_end/UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json'))
        limits=json.loads(z.read('audit/end_to_end/TRACK3_10_LIMITATIONS_WITH_EVIDENCE.json'))
        fixes=json.loads(z.read('audit/end_to_end/TRACK3_14_IMPLEMENTATION_FIXES_AND_EVIDENCE.json'))
        assert len(issues)==163 and len(unique)==142 and len(limits)==10 and len(fixes)==14
        counts=collections.Counter(r['stage'] for r in issues)
        assert counts=={'DOMAIN1_TO_5':111,'TRACK1_21_ADJUDICATED':21,'TRACK2_MATD3_MASAC':31},counts
        hist=json.loads(z.read('audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.json'))
        t1=json.loads(z.read('audit/track1/TRACK1_21_STATUS_AFTER_CPU.json'))
        t2=json.loads(z.read('audit/track2/TRACK2_31_STATUS_AFTER_CPU.json'))
        assert len(hist)==111 and len(t1)==21 and len(t2)==31
        histids={r['bug_id'] for r in hist};t1ids={r['id'] for r in t1};t2ids={r['id'] for r in t2}
        assert t1ids.issubset(histids) and t2ids.isdisjoint(histids)
        assert {r['issue_id'] for r in unique}==histids|t2ids
        assert {r['unique_issue_id'] for r in issues}==histids|t2ids
        assert {r['id'] for r in limits}=={f'T3-LIMIT-{i:02d}' for i in range(1,11)}
        assert {r['id'] for r in fixes}=={f'T3-FIX-{i:02d}' for i in range(1,15)}
        assert [r['id'] for r in t2]==[f'T2-{i:02d}' for i in range(1,32)]
        for rec in issues:
            assert rec['root_cause'] and rec['changed_or_decided'] and rec['why_unfixed_partial_or_rejected']
            for p in rec['test_evidence']:assert p in name_set,('MISSING_EVIDENCE',rec['record_id'],p)
        for rec in limits+fixes:
            assert rec['evidence_files'] and all(p in name_set for p in rec['evidence_files']),rec['id']
        assert [r['id'] for r in t2 if r['status']=='REJECTED_NO_CODE_CHANGE']==['T2-21','T2-31']
        assert [r['bug_id'] for r in hist if r['evidence_type']=='SOURCE_REVIEW_ONLY']==[
            'D1-03','D1-07','D5-10','D5-12','D5-13','D5-17']
        orig_2=z.read('audit/end_to_end/original_user_input/adjudication/track2_adjudicated.md').decode()
        for rec in t2:assert rec['original_adjudication_row_unmodified'] in orig_2
        for t in t1:
            assert all(p in name_set for p in t['source_paths']+t['evidence']+[t['original_audit_record']]),t['id']
        oldproof=json.loads(z.read('audit/master_domains_1_to_5/EVIDENCE_VERIFICATION_111.json'))
        assert len(oldproof['unique_evidence_files'])==106
        for n,d in oldproof['unique_evidence_files'].items():
            assert sha(z.read(n))==d['sha256'],('OLD_SHA_FAIL',n)
        report=z.read('audit/end_to_end/BAO_CAO_DAY_DU_TU_DAU_DEN_CUOI_111_21_31_TRACK3_10_VI.md').decode()
        for regex,count in ((r'^### D[1-5]-\d{2}',111),
                            (r'^### Track 1 D[1-5]-\d{2}',21),
                            (r'^### T2-\d{2}',31),
                            (r'^### T3-LIMIT-\d{2}',10),
                            (r'^### T3-FIX-\d{2}',14)):
            assert len(re.findall(regex,report,re.M))==count,(regex,count)
        assert '501 passed, 144 subtests passed' in z.read('audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log').decode()
        assert '424 passed, 144 subtests passed' in z.read('audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log').decode()
        assert '458 passed, 144 subtests passed' in z.read('audit/track3/FINAL_TRACK1_PLUS_TRACK3_SELECTED_CPU_REGRESSION.log').decode()
        for algo in ('matd3','masac'):
            smoke=z.read(f'audit/track2/REAL_NEIGHBOR82_{algo}_MASKED_OPTIMIZER_CPU_SMOKE.log').decode()
            assert '"total_updates": 4' in smoke
        gpu=json.loads(z.read('audit/end_to_end/ENVIRONMENT_GPU_GATE_EVIDENCE.json'))
        assert gpu['torch_cuda_available'] is False and gpu['warp_cuda_available'] is False
        assert gpu['torch_cuda_device_count']==0 and gpu['torch_version'].startswith('2.7.')
        nb=json.loads(z.read('notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb'))
        assert len(nb['cells'])==13
        for c in nb['cells']:
            if c['cell_type']=='code':ast.parse(''.join(c['source']))
        for code in ('baselines_clean/zero_drift_adam_fp32.py',
                     'baselines_clean/masac_benchmarl_fp32.py',
                     'baselines_clean/matd3_benchmarl_fp32.py',
                     'uav_network/algorithms/baselines/hybrid_matd3_v344.py',
                     'audit/end_to_end/BUILD_CONSOLIDATED_REPORT.py'):
            ast.parse(z.read(code).decode())
        upstream=[p for p in filenames if p.startswith('third_party/UavNetSim/')]
        assert len(upstream)==136,len(upstream)
        assert meta['upstream_UavNetSim_pinned_commit']=='c2703f24eb58cdb557a5f67ded5c7b0368a964ed'
        assert meta['audit_records_total_with_overlaps']==163 and meta['unique_issue_ids_total']==142
        assert meta['track3_limitations_count']==10 and meta['track3_implementation_fix_count']==14
        assert len(tracked)>3850
        assert 'V394_TRACK2_MATD3_MASAC_START_HERE.md' in name_set
        assert all(p in name_set for p in ('audit/track1/PATCH_V394_TRACK1_ALL_CODE_TESTS.diff',
             'audit/track2/TRACK2_FULL_SOURCE_PATCH.diff',
             'audit/track3/PATCH_V394_TRACK3_CODE_NOTEBOOK_TESTS.diff'))
    print('ALL_TRACKS_FULL_SOURCE_ZIP_VERIFIED',path.name,
          'entries',len(filenames),'tracked',len(tracked),'upstream_UavNetSim',len(upstream),
          'historical_D1_D5',len(hist),'Track1',len(t1),'Track2',len(t2),
          'all_records',len(issues),'unique_IDs',len(unique),'Track3_fixes',len(fixes),
          'Track3_open_limits',len(limits),'original_2plus1_documents',len(originals),
          'historical_evidence_SHA',106,'GPU_DEFERRED_NO_CUDA','CPU_501_PASS')

if __name__=='__main__':verify(Path(sys.argv[1]))
