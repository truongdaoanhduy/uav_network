#!/usr/bin/env python3
"""Evidence-preserving verifier of V395 six-limit CPU-adjudicated FULL SOURCE ZIP.

No GPU is assumed. SHA256 manifest proves every archived byte excluding itself;
163 historical audit records, upstream 136, original 27-file user input, and
6 new root-cause RED/GREEN records are checked separately.
"""
from __future__ import annotations
import ast,collections,hashlib,io,json,re,sys
from pathlib import Path
from zipfile import ZipFile


def sha(b:bytes)->str:return hashlib.sha256(b).hexdigest()

def verify(p:Path):
 with ZipFile(p) as z:
  assert z.testzip() is None,'ZIP CRC failure'
  names=z.namelist();index=set(names)
  assert len(index)==len(names) and len(index)>=4090,len(index)
  manifest=z.read('SOURCE_SHA256_MANIFEST.txt').decode().splitlines()
  assert len(manifest)==len(names)-1
  seen=set()
  for line in manifest:
   d,n=line.split('  ',1)
   assert n in index and n not in seen and sha(z.read(n))==d,('BAD_SHA256',n)
   seen.add(n)
  assert seen==index-{'SOURCE_SHA256_MANIFEST.txt'}
  meta=json.loads(z.read('RELEASE_METADATA.json'))
  assert meta['release']=='V395_6_LIMITS_CPU_VERIFIED_FULL_SOURCE_ALL_V394_HISTORY'
  assert meta['gpu_training_executed'] is False
  assert meta['cuda_parity_verified'] is False
  assert meta['production_routing']=='neighbor82 (no production DSDV)'
  assert meta['original_user_v395_bundle_sha256']=='8a09a3dd7bc6a14b43d3fd62ef1b8ec15f5420839680e16e3ae47ff5ec5041d1'
  summary=json.loads(z.read('audit/v395_six_limits/CPU_VERIFICATION_FINAL_SUMMARY.json'))
  assert summary['six_status_count']==6
  records=json.loads(z.read('audit/v395_six_limits/V395_6_LIMITS_STATUS_ROOT_CAUSE_EVIDENCE.json'))
  assert len(records)==6 and {r['id'] for r in records}=={f'T3-LIMIT-{i:02d}' for i in (3,4,5,6,7,10)}
  for r in records:
   assert r['verdict'] and r['error'] and r['fix'] and r['remaining']
   for item in r['modified']+r['red']+r['green']:
    assert item in index,('MISSING_SOURCE_OR_TEST_EVIDENCE',r['id'],item)
  for n in ('START_HERE_V395_6_LIMITS_CPU_AUDITED_FULL_SOURCE.md',
            'audit/v395_six_limits/BAO_CAO_6_LIMITS_RED_GREEN_NGUYEN_NHAN_VI.md',
            'audit/v395_six_limits/VERIFY_V395_6_LIMITS_FULL_ZIP.py',
            'audit/v395_six_limits/ORIGINAL_V395_USER_SUBMITTED_PATCH_AND_EVIDENCE_20261211.zip',
            'audit/end_to_end/ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.json',
            'audit/end_to_end/UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json',
            'audit/track1/TRACK1_21_STATUS_AFTER_CPU.json',
            'audit/track2/TRACK2_31_STATUS_AFTER_CPU.json',
            'audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.json',
            'audit/track3/reference_input/V394_GPU_2xT4_FP32_MATD3_MASAC_AND_REMAINING21_FIXES_20261211.zip',
            'notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb',
            'requirements.txt','requirements/cpu.txt',
            'baselines_clean/unified_e2e_train_eval_2xt4.py',
            'baselines_clean/gpu_ring_replay_1m_fp32.py',
            'baselines_clean/masac_benchmarl_fp32.py',
            'tests/test_v395_six_limit_real_regressions.py',
            'tests/test_v386_w5_uq88_count_reward.py'):
   assert n in index,('MISSING_REQUIRED',n)
  old_a=json.loads(z.read('audit/end_to_end/ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.json'))
  old_b=json.loads(z.read('audit/end_to_end/UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json'))
  assert len(old_a)==163 and len(old_b)==142
  old_proof=json.loads(z.read('audit/master_domains_1_to_5/EVIDENCE_VERIFICATION_111.json'))
  assert len(old_proof['unique_evidence_files'])==106
  for n,v in old_proof['unique_evidence_files'].items():
   assert sha(z.read(n))==v['sha256'],('HISTORICAL_SHA_BAD',n)
  prior_records=json.loads(z.read('audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.json'))
  t1=json.loads(z.read('audit/track1/TRACK1_21_STATUS_AFTER_CPU.json'))
  t2=json.loads(z.read('audit/track2/TRACK2_31_STATUS_AFTER_CPU.json'))
  assert len(prior_records)==111 and len(t1)==21 and len(t2)==31
  assert {x['id'] for x in t1}.issubset({x['bug_id'] for x in prior_records})
  old_user=z.read('audit/v395_six_limits/ORIGINAL_V395_USER_SUBMITTED_PATCH_AND_EVIDENCE_20261211.zip')
  assert sha(old_user)=='8a09a3dd7bc6a14b43d3fd62ef1b8ec15f5420839680e16e3ae47ff5ec5041d1'
  with ZipFile(io.BytesIO(old_user)) as source:
   assert source.testzip() is None
   assert len(source.namelist())==27
   docs=0
   for name in source.namelist():
    if name.endswith('/') or name.endswith('.py'):continue
    out='audit/v395_six_limits/original_research_and_audits_unmodified/'+name
    assert z.read(out)==source.read(name),('V395_USER_REPORT_MUTATED',name)
    docs+=1
  assert docs==9,docs
  assert '31 passed in' in z.read('audit/v395_six_limits/evidence/FINAL_V395_31_AFTER_ALL_FIXES_CPU.log').decode()
  assert '68 passed in' in z.read('audit/v395_six_limits/evidence/FINAL_V395_66_PLUS_V386_CPU.log').decode()
  assert '12 passed in' in z.read('audit/v395_six_limits/evidence/FINAL_NEW_12_ADVERSARIAL_AND_CONTRACT_CPU.log').decode()
  assert '4 passed,' in z.read('audit/v395_six_limits/evidence/FINAL_T3_LIMIT06_FOUR_ALGO_EXACT_RESUME_WITH_SOURCE_DIGEST_CPU.log').decode()
  assert '5/5 passed' in z.read('audit/v395_six_limits/evidence/GREEN_BASELINES_REPLAY_CPU.log').decode()
  assert 'AST_PARSED_OK 1377 FAILED 0' in z.read('audit/v395_six_limits/evidence/SOURCE_AST_PARSE_ALL_PYTHON_CPU.log').decode()
  assert 'RED_ACCEPTED_INCOMPATIBLE_SEED' in z.read('audit/v395_six_limits/evidence/RED_T3_LIMIT06_REAL_WORLD_RESUME_CONTRACT_CPU.log').decode()
  assert 'REJECTED_INCOMPATIBLE_SEED' in z.read('audit/v395_six_limits/evidence/GREEN_T3_LIMIT06_REAL_WORLD_RESUME_CONTRACT_CPU.log').decode()
  assert 'COUNT_OUTSIDE_UNIT_DISK 172' in z.read('audit/v395_six_limits/evidence/RED_T3_LIMIT07_WARMUP_SQUARE_OUTSIDE_DISK_CPU.log').decode()
  assert 'SILENT_GCS_OFFERED 0.0 MATURED_PDR None' in z.read('audit/v395_six_limits/evidence/GREEN_T3_LIMIT04_NO_GCS_OFFERS_RETURNS_NONE_CPU.log').decode()
  notebook=json.loads(z.read('notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb'))
  assert len(notebook['cells'])==13
  tracked=z.read('SOURCE_GIT_TRACKED_PATHS.txt').decode().splitlines()
  assert len(tracked)==meta['git_tracked_regular_files_included']
  assert len(tracked)>=3910,len(tracked)
  assert set(tracked).issubset(index)
  upstream=[x for x in index if x.startswith('third_party/UavNetSim/')]
  assert len(upstream)==136,len(upstream)
  for src in ('baselines_clean/unified_e2e_train_eval_2xt4.py','baselines_clean/masac_benchmarl_fp32.py',
              'scripts/gpu/one_hop_world_v365.py','tests/test_v395_six_limit_real_regressions.py'):
   ast.parse(z.read(src).decode(),src)
 print('V395_SIX_LIMITS_FULL_SOURCE_EVIDENCE_PASS',p.name,
       'files',len(index),'git_regular_files',len(tracked),'upstream',len(upstream),
       'old_issues',len(old_a),'unique',len(old_b),'new_verified_six',len(records),
       'verbatim_v395_docs',docs,'historic_evidence_sha',106,
       'CPU_PASS_31_68_12_4_5','CUDA_DEFERRED')


if __name__=='__main__':verify(Path(sys.argv[1]))
