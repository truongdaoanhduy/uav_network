#!/usr/bin/env python3
"""Verify full-code archive CRC, manifest, historical issues, 4-algo CPU evidence.

This script does NOT claim or run CUDA benchmark/parity, nor independent model
review. The intended release is an immutable ZIP below 45 MiB.
"""
from __future__ import annotations
import ast,hashlib,io,json,re,sys
from pathlib import Path
from zipfile import ZipFile

def sha256(b:bytes)->str:return hashlib.sha256(b).hexdigest()

def verify(path:Path)->None:
    assert path.stat().st_size < 45*1024**2
    with ZipFile(path) as z:
        assert z.testzip() is None
        names=z.namelist();found=set(names)
        assert len(names)==len(found) and len(names)>=4100,len(names)
        manifest=z.read('SOURCE_SHA256_MANIFEST.txt').decode().splitlines()
        assert len(manifest)==len(names)-1
        seen=set()
        for line in manifest:
            dg,name=line.split('  ',1)
            assert name not in seen and name in found
            assert sha256(z.read(name))==dg,('FILE_HASH_MISMATCH',name)
            seen.add(name)
        assert seen==found-{'SOURCE_SHA256_MANIFEST.txt'}
        meta=json.loads(z.read('RELEASE_METADATA.json'))
        assert meta['release']=='V395_FOUR_ALGORITHMS_E2E_FP32_CPU_VERIFIED_FULL_SOURCE'
        assert meta['full_source'] is True
        assert meta['gpu_training_executed'] is False
        assert meta['cuda_parity_verified'] is False
        assert meta['convergence_superiority_proven'] is False
        assert meta['production_routing']=='neighbor82 (no production DSDV)'
        assert meta['previous_v395_six_limit_full_zip_sha256']=='ce3d7d921d5d7388f8dcb6a2db8fda0df8257a937b589c9bba99c3a7ea6c592d'
        required=[
          'START_HERE_V395_4_ALGORITHM_E2E_CPU_AUDITED_FULL_SOURCE.md',
          'audit/v395_four_algo/BAO_CAO_4_THUAT_TOAN_E2E_FP32_RED_GREEN_VI.md',
          'audit/v395_four_algo/FOUR_ALGORITHM_CPU_ADJUDICATION.json',
          'audit/v395_four_algo/VERIFY_V395_FOUR_ALGO_FULL_ZIP.py',
          'audit/v395_four_algo/VERIFY_REAL_NEIGHBOR82_FOUR_RESUMES_CPU.py',
          'audit/v395_four_algo/RUN_REAL_NEIGHBOR82_FOUR_ALGO_CPU_SMOKES.py',
          'baselines_clean/zero_drift_distributional_fp32.py',
          'baselines_clean/normalization_fp32.py',
          'baselines_clean/matd3_benchmarl_fp32.py',
          'baselines_clean/masac_benchmarl_fp32.py',
          'baselines_clean/fast_matd3_simbav2_fp32.py',
          'baselines_clean/flash_masac_dist_fp32.py',
          'baselines_clean/unified_e2e_train_eval_2xt4.py',
          'baselines_clean/gpu_ring_replay_1m_fp32.py',
          'tests/test_v395_four_algo_deep_contracts.py',
          'audit/v395_six_limits/BAO_CAO_6_LIMITS_RED_GREEN_NGUYEN_NHAN_VI.md',
          'audit/v395_six_limits/V395_6_LIMITS_STATUS_ROOT_CAUSE_EVIDENCE.json',
          'audit/v395_six_limits/ORIGINAL_V395_USER_SUBMITTED_PATCH_AND_EVIDENCE_20261211.zip',
          'audit/end_to_end/ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.json',
          'audit/end_to_end/UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json',
          'audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.json',
          'audit/track1/TRACK1_21_STATUS_AFTER_CPU.json',
          'audit/track2/TRACK2_31_STATUS_AFTER_CPU.json',
          'notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb',
          'requirements.txt','requirements/cpu.txt',
          'SOURCE_GIT_TRACKED_PATHS.txt',
        ]
        assert all(x in found for x in required),[x for x in required if x not in found]
        assert len(json.loads(z.read('audit/end_to_end/ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.json')))==163
        assert len(json.loads(z.read('audit/end_to_end/UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json')))==142
        oldproof=json.loads(z.read('audit/master_domains_1_to_5/EVIDENCE_VERIFICATION_111.json'))
        assert len(oldproof['unique_evidence_files'])==106
        for n,v in oldproof['unique_evidence_files'].items():
            assert sha256(z.read(n))==v['sha256'],('HISTORICAL_EVIDENCE_CHANGED',n)
        old6=json.loads(z.read('audit/v395_six_limits/V395_6_LIMITS_STATUS_ROOT_CAUSE_EVIDENCE.json'))
        assert len(old6)==6
        for rec in old6:
            for n in rec['red']+rec['green']+rec['modified']:
                assert n in found,('OLD_SIX_MISSING',n)
        old_user=z.read('audit/v395_six_limits/ORIGINAL_V395_USER_SUBMITTED_PATCH_AND_EVIDENCE_20261211.zip')
        assert sha256(old_user)=='8a09a3dd7bc6a14b43d3fd62ef1b8ec15f5420839680e16e3ae47ff5ec5041d1'
        with ZipFile(io.BytesIO(old_user)) as oz:
            assert oz.testzip() is None and len(oz.namelist())==27
        assert len([x for x in found if x.startswith('third_party/UavNetSim/')])==136
        assert len(json.loads(z.read('notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb'))['cells'])==13
        audit=json.loads(z.read('audit/v395_four_algo/FOUR_ALGORITHM_CPU_ADJUDICATION.json'))
        assert len(audit['algorithms'])==4 and audit['gpu_used'] is False
        assert audit['convergence_rank_proven'] is False
        assert audit['replay_slots_physical_E1024_T977']==1000448
        for a,v in audit['algorithms'].items():
            assert v['production_fix_verified_cpu'] is True
            assert v['q1_optimization_superiority_proven'] is False
            for k in ('smoke_log','hl_gauss_smoke_log'):
                if k in v:assert v[k] in found,(a,v[k])
        for _,name in audit['evidence'].items():assert name in found,name
        passlog=z.read('audit/v395_four_algo/evidence/FINAL_FOUR_ALGO_FULL_SELECTED_PYTEST_CPU.log').decode()
        assert '125 passed in' in passlog
        deep=z.read('audit/v395_four_algo/evidence/FINAL_NEW_DEEP_CONTRACTS_STRICT_FP32_ZERO_SYNC_CPU.log').decode()
        assert '26 passed in' in deep
        baseline=z.read('audit/v395_four_algo/evidence/FINAL_FOUR_ALGO_BASELINE_REPLAY_CONTRACT_CPU.log').decode()
        assert '5/5 passed' in baseline
        resume=z.read('audit/v395_four_algo/evidence/REAL_FOUR_ALGO_BIT_EXACT_WORLD_FULL_SESSION_CPU.log').decode()
        assert 'FOUR_ALGO_REAL_CPU_BITEXACT_RESUME_PASS 4' in resume
        for algo in ('matd3','masac','fast_matd3_simbav2','flash_masac_dist'):
            assert f'{algo} REAL_NEIGHBOR82_FULL_SESSION_ALL_STATES_EXACT_MATCH' in resume
        original_red=z.read('audit/v395_four_algo/evidence/RED_DISTRIBUTIONAL_ZERO_DRIFT_REWARD_RESET_CPU.log').decode()
        assert '7 failed in' in original_red
        critic_red=z.read('audit/v395_four_algo/evidence/RED_CANONICAL_ALL_DEAD_CRITIC_MASK_CPU.log').decode()
        assert '6 failed,' in critic_red
        assert 'unrecognized arguments: --replay-capacity' in z.read('audit/v395_four_algo/evidence/RED_RUNNER_REPLAY_CAPACITY_REJECTED.log').decode()
        assert 'AST_ALL_PYTHON_PASS 1385 FAIL 0' in z.read('audit/v395_four_algo/evidence/AST_ALL_PYTHON_V395_FOUR_ALGO_CPU.log').decode()
        tracked=z.read('SOURCE_GIT_TRACKED_PATHS.txt').decode().splitlines()
        assert len(tracked)==meta['git_tracked_regular_files_included']
        assert len(tracked)>=3980,len(tracked)
        assert set(tracked).issubset(found)
        for name in ('baselines_clean/unified_e2e_train_eval_2xt4.py',
                     'baselines_clean/normalization_fp32.py',
                     'baselines_clean/zero_drift_distributional_fp32.py',
                     'baselines_clean/matd3_benchmarl_fp32.py',
                     'baselines_clean/masac_benchmarl_fp32.py',
                     'baselines_clean/fast_matd3_simbav2_fp32.py',
                     'baselines_clean/flash_masac_dist_fp32.py',
                     'tests/test_v395_four_algo_deep_contracts.py'):
            ast.parse(z.read(name).decode(),name)
    print('V395_FOUR_ALGO_CPU_FULL_SOURCE_EVIDENCE_PASS',path.name,
        'files',len(names),'tracked',len(tracked),'upstream',136,
        'historical',163,'unique',142,'prev6',6,'real_algos',4,
        'CPU_REGRESSION_125','DEEP_26','BASELINE_5','REAL_RESUME_4',
        'CUDA_DEFERRED')

if __name__=='__main__':verify(Path(sys.argv[1]))
