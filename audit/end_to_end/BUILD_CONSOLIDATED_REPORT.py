#!/usr/bin/env python3
"""Deterministic 111+21+31 no-omission evidence report builder (remote Sandbox)."""
from __future__ import annotations
import collections,csv,datetime,hashlib,json,re,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'audit/end_to_end'
OUT.mkdir(parents=True,exist_ok=True)
R=ROOT/'audit'

def read_json(path:str):return json.loads((ROOT/path).read_text())
def sha(path:Path):return hashlib.sha256(path.read_bytes()).hexdigest()
def evidence_kind(paths:list[str], fallback:str):
    return 'DIRECT_OR_REGRESSION_LOG' if paths else fallback

historical=read_json('audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.json')
track1=read_json('audit/track1/TRACK1_21_STATUS_AFTER_CPU.json')
track2=read_json('audit/track2/TRACK2_31_STATUS_AFTER_CPU.json')
assert len(historical)==111 and len(track1)==21 and len(track2)==31
assert len({r['bug_id'] for r in historical})==111
assert len({r['id'] for r in track1})==21
assert len({r['id'] for r in track2})==31
by_id={r['id']:r for r in track1}
assert set(by_id).issubset({r['bug_id'] for r in historical})
assert all(re.fullmatch(r'D[1-5]-\d{2}',r['bug_id']) for r in historical)
assert all(re.fullmatch(r'T2-\d{2}',r['id']) for r in track2)

records=[]
unique=[]
source_only=[]
for old in historical:
    key=old['bug_id'];new=by_id.get(key)
    base_ev=old['evidence_paths'];source_only_flag=old['evidence_type']=='SOURCE_REVIEW_ONLY'
    assert all((ROOT/f).is_file() for f in base_ev),key
    if source_only_flag:
        assert not base_ev,key
        source_only.append(key)
    updated_evidence=new['evidence'] if new else []
    assert all((ROOT/f).is_file() for f in updated_evidence),key
    origin=old.get('reason_remaining_or_not_applied','') or 'Hồ sơ Miền 1–5 đánh dấu CPU_PASS; không có lý do tồn đọng ở bước đó. Không đồng nghĩa đã chứng minh GPU/không còn lỗi khác.'
    rec=dict(
        record_id=f'HIST-{key}',unique_issue_id=key,stage='DOMAIN1_TO_5',domain=old['domain'],
        historical_status=old['normalized_status'],stage_status=old['normalized_status'],
        is_current_stage=False if new else True,
        title=old['audit_title'],severity=old['severity'],
        root_cause=old['root_cause_from_audit'],
        changed_or_decided=old['patch_or_decision_as_reported'],
        why_unfixed_partial_or_rejected=origin,
        source_locations=[old['source_location_original']],
        test_evidence=base_ev,
        evidence_quality=old['evidence_type'],
        audit_verdict=old['audit_verdict'],
        original_report=old['source_report'],
        newer_record_id=f'TRACK1-{key}' if new else None,
        distinction='HISTORICAL_STATUS_SUPERSEDED_BY_TRACK1' if new else 'DOMAIN1_TO_5_LAST_DOCUMENTED',
    )
    records.append(rec)
    unique.append(dict(issue_id=key,type='DOMAIN1_TO_5',domain=old['domain'],
        original_status=old['normalized_status'],
        latest_documented_status=new['state'] if new else old['normalized_status'],
        latest_stage='TRACK1_RE_ADJUDICATED' if new else 'DOMAIN1_TO_5',
        original_problem=old['root_cause_from_audit'],
        latest_fix=new['done'] if new else old['patch_or_decision_as_reported'],
        latest_reason_unresolved=new['why_not_full'] if new else origin,
        source_locations=new['source_paths'] if new else [old['source_location_original']],
        evidence_files=list(dict.fromkeys(base_ev+updated_evidence)),
        historical_provenance=f'HIST-{key}',
        latest_provenance=f'TRACK1-{key}' if new else f'HIST-{key}'))

for t in track1:
    rec=dict(
        record_id=f'TRACK1-{t["id"]}',unique_issue_id=t['id'],stage='TRACK1_21_ADJUDICATED',
        domain=int(t['id'][1]),historical_status=t['original_status'],stage_status=t['state'],
        is_current_stage=True,title=t['original_title'],severity=f'TIER{t["tier"]}',
        root_cause=t['original_cause'],changed_or_decided=t['done'],
        why_unfixed_partial_or_rejected=t['why_not_full'],
        source_locations=t['source_paths'],test_evidence=t['evidence'],
        evidence_quality='DIRECT_OR_REGRESSION_LOG' if t['evidence'] else 'SOURCE_REVIEW_ONLY',
        audit_verdict=t['source_verdict'],original_report='audit/track1/TRACK1_21_ADJUDICATED_REPORT_VI.md',
        newer_record_id=None,distinction='TRACK1_RE_ADJUDICATION_NEWEST_FOR_DOMAIN_ID')
    assert t['why_not_full'],t['id']
    records.append(rec)

for t in track2:
    rec=dict(record_id=f'TRACK2-{t["id"]}',unique_issue_id=t['id'],stage='TRACK2_MATD3_MASAC',
       domain=None,historical_status=None,stage_status=t['status'],
       is_current_stage=True,title=t['original_adjudication_row_unmodified'].split('|')[1].strip(),
       severity='P0_OR_P1_IN_ORIGINAL_ADJUDICATION',root_cause=t['root_cause'],
       changed_or_decided=t['changes_and_cpu_evidence'],
       why_unfixed_partial_or_rejected=t['unresolved_reason'],
       source_locations=['audit/track2/reference_input/track2_adjudicated.md'],
       test_evidence=t['evidence_files'],
       evidence_quality='DIRECT_OR_REGRESSION_LOG',audit_verdict=t['adjudicator_verdict'],
       original_report='audit/track2/TRACK2_ALL_31_DETAILED_REPORT_VI.md',
       original_adjudication_row=t['original_adjudication_row_unmodified'],
       newer_record_id=None,distinction='CANONICAL_NOT_LEGACY_UNLESS_EXPLICIT')
    assert t['unresolved_reason']
    records.append(rec)
    unique.append(dict(issue_id=t['id'],type='TRACK2_MATD3_MASAC',domain=None,
        original_status=t['adjudicator_verdict'],latest_documented_status=t['status'],
        latest_stage='TRACK2',original_problem=t['root_cause'],
        latest_fix=t['changes_and_cpu_evidence'],
        latest_reason_unresolved=t['unresolved_reason'],
        source_locations=['audit/track2/reference_input/track2_adjudicated.md'],
        evidence_files=t['evidence_files'],historical_provenance=None,
        latest_provenance=f'TRACK2-{t["id"]}'))

assert len(records)==163,len(records)
assert len(unique)==142,len(unique)
assert set(source_only)=={'D1-03','D1-07','D5-10','D5-12','D5-13','D5-17'},source_only
assert len([r for r in records if r['stage']=='TRACK1_21_ADJUDICATED'])==21
assert len([r for r in records if r['stage']=='TRACK2_MATD3_MASAC'])==31
for rec in records:
    for p in rec['test_evidence']:
        assert (ROOT/p).is_file(),(rec['record_id'],p)
    assert rec['root_cause'],rec['record_id']
    assert rec['changed_or_decided'],rec['record_id']
    assert rec['why_unfixed_partial_or_rejected'],rec['record_id']

source_track3=(R/'track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md').read_text()
limited=source_track3.split('### Chưa xong / không được xem như hoàn tất',1)[1].split('\n## ',1)[0]
items=re.findall(r'^(\d+)\. (.+)$',limited,re.M)
assert len(items)==10,items
track3_evidence={
 1:['audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json','audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.log'],
 2:['audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json','audit/track3/GPU_VALIDATION_GUARD_CPU_REGRESSION.log'],
 3:['audit/track1/NUMPY_READBACKS_NEW.log','audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log'],
 4:['audit/track3/TERMINAL_PDR_BEFORE_TRACK3.json','audit/track3/TERMINAL_PDR_AFTER_TRACK3.json','audit/track3/GREEN_TERMINAL_PDR_CPU.log'],
 5:['audit/track3/GREEN_REPLAY_STAGE1_CPU.log','audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json'],
 6:['audit/track3/REAL_NEIGHBOR82_MASAC_CPU_CHECKPOINT.log','audit/track3/GREEN_DUAL_SEED_CHECKPOINT_CPU.log'],
 7:['audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log','audit/track2/TRACK2_ALL_31_DETAILED_REPORT_VI.md'],
 8:['audit/track3/GREEN_STREAM_PREFLIGHT_LAUNCHER_CPU.log','audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json'],
 9:['audit/track2/reference_input/track2_adjudicated.md','audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log'],
 10:['audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log','audit/master_domains_1_to_5/KNOWN_TEST_FAILURES_AND_LIMITS.md'],
}
track3_limitations=[]
for index,text in items:
    i=int(index);paths=track3_evidence[i]
    assert all((ROOT/p).is_file() for p in paths)
    track3_limitations.append(dict(id=f'T3-LIMIT-{i:02d}',status='OPEN_OR_DEFERRED',
        source_verbatim=text,root_cause_or_reason=text,
        why_not_claimed_fixed='The corresponding source explicitly declares this limit; no evidence of completion of its named GPU/legacy/final-policy gate in this package.',
        evidence_files=paths,source_report='audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md'))
assert len(track3_limitations)==10

(OUT/'ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.json').write_text(json.dumps(records,indent=2,ensure_ascii=False)+'\n')
(OUT/'UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json').write_text(json.dumps(unique,indent=2,ensure_ascii=False)+'\n')
(OUT/'TRACK3_10_LIMITATIONS_WITH_EVIDENCE.json').write_text(json.dumps(track3_limitations,indent=2,ensure_ascii=False)+'\n')
columns=['record_id','unique_issue_id','stage','domain','historical_status','stage_status','is_current_stage',
    'title','severity','root_cause','changed_or_decided','why_unfixed_partial_or_rejected',
    'source_locations','test_evidence','evidence_quality','audit_verdict','original_report','newer_record_id',
    'distinction','original_adjudication_row']
with (OUT/'ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader()
    for r in records:
        row=r.copy()
        for k in ('source_locations','test_evidence'):row[k]=' ; '.join(row[k])
        w.writerow(row)

no_logs_by_stage=collections.Counter(r['stage'] for r in records if not r['test_evidence'])
summary={
 'report_date':'2026-12-11',
 'historic_domain_findings':111,
 'track1_re_adjudications_of_existing_domain_ids':21,
 'track2_new_algorithm_issue_ids':31,
 'audit_records_total_with_overlaps':163,
 'unique_issue_ids_total':142,
 'track3_distinct_source_declared_limitations':10,
 'track3_implementation_fix_rows':14,
 'historical_domain_status':dict(collections.Counter(r['normalized_status'] for r in historical)),
 'track1_latest_status':dict(collections.Counter(r['state'] for r in track1)),
 'track2_latest_status':dict(collections.Counter(r['status'] for r in track2)),
 'historical_source_review_only_ids':source_only,
 'historical_evidence_types':dict(collections.Counter(r['evidence_type'] for r in historical)),
 'all_current_stage_records_without_test_log':dict(no_logs_by_stage),
 'last_cpu_selected_regression':'501 passed, 144 subtests passed',
 'actual_cuda_parity_verified':False,
 'actual_t4x2_trained':False,
 'old_trainer_fully_migrated_to_canonical':False,
 'production_routing':'Neighbor82; DSDV historical parity comparison only',
 'exact_checkpoint_resume_supported':False,
 'proof_all_repo_tests_green':False,
 'sources':{
  'domain':'audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.json',
  'track1':'audit/track1/TRACK1_21_STATUS_AFTER_CPU.json',
  'track2':'audit/track2/TRACK2_31_STATUS_AFTER_CPU.json',
  'track3':'audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md',
  'last_regression':'audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log',
 },
}
(OUT/'SUMMARY_163_RECORDS_142_UNIQUE.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')

fmt=lambda items: ', '.join(f'`{x}`' for x in items) if items else 'Không có log trực tiếp trong giai đoạn này (SOURCE_REVIEW_ONLY).'
section=['# V394 — Báo cáo kiểm toán ĐẦY ĐỦ từ Miền 1–5 → Track 1 → Track 3 → Track 2',
'', '**Mục đích:** Không bỏ sót bất kỳ dòng kiểm toán nào từ hồ sơ 2+1 cho 21 mục, mở khóa CUDA, notebook 2×T4 và hồ sơ `adjudication/track2_adjudicated.md`.',
'', '## 0. Đếm đúng, không trộn trạng thái của các vòng',
'', '- **111 kết luận D1–D5**: 90 `CPU_PASS`, 15 `PARTIAL_CPU_PASS`, 4 `DEFERRED`, 1 `NOT_REPRODUCED`, 1 `REJECTED_CONFLICT` (**trạng thái lịch sử**).',
'- **21 kết luận Track 1** thẩm định lại chính **21 ID chưa CPU_PASS từ D1–D5**. Đây không phải 21 bug hoàn toàn mới, mà là phiên bản *mới hơn* của 21 ID đã có.',
'- **31 kết luận Track 2** là mã riêng T2-01…T2-31: 18 canonical CPU pass nhưng legacy unchanged, 2 canonical+legacy patched, 9 partial, 2 rejected.',
'- **163 hồ sơ theo giai đoạn = 111 + 21 + 31**, tương ứng **142 mã lỗi duy nhất = 111 + 31**; giữ nguyên cả bản gốc và phán quyết mới nhất. **Track 3** không có bộ ID cùng kiểu mà có **10 giới hạn được chính báo cáo gốc liệt kê** (thêm vào mục C, không tự nâng tổng 142).',
'- **6 mục D1–D5 thiếu log trực tiếp tại thời điểm kiểm toán cũ**: '+fmt(source_only)+'. Đây là hồ sơ `SOURCE_REVIEW_ONLY`, *không* được tuyên bố đã có test tại giai đoạn đó. Một số được bổ sung kiểm thử sau tại Track 1.',
'- **CPU selected regression cuối**: `501 passed, 144 subtests passed`. Đây là tập test chọn lọc, **không** phải mọi test của repo; lịch sử V386 UQ8.8 eta0 từng fail trên wide suite vẫn giữ log.',
'- **CUDA driver vắng mặt**: `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json` (`torch_cuda_available=false`,`warp_cuda_available=false`, `visible_cuda_devices=0`). Không có test GPU CUDA parity, VRAM T4 hay 2×T4 end-to-end.',
'', '## 1. Những phần đã sửa có chứng cứ kiểm tra',
'', '- **D1–D5:** đọc từng mã D1-01…D5-27 phía dưới; 90 CPU_PASS theo hồ sơ lịch sử, không suy rộng GPU.',
'- **Track 1:** cấu hình devices CUDA có gate CPU nhưng chưa chạy device; 5 HAS_WARP import guards, ACK preflight/cap bounds, Zhang MAX UQ8.8 helper, giảm một phần readback, cache env flags production. RED 4 lỗi, 424 CPU passed trên tập hồi quy khi hoàn thành Track 1.',
'- **Track 3:** đã đối chiếu đúng 14 hàng sửa đổi trong báo cáo Track3; triển khai replay FP32 1,000,448 slots (E1024×T977), batch 2048, nén `next_obs` với `pending_next`, full strict FP32, `terminated` tách `truncated`, thực thi real Neighbor82 CPU, 13-cell Kaggle notebook 2×T4, device preflight. CUDA chưa chạy, VRAM chỉ estimator.',
'- **Track 2:** canonical MATD3 và MASAC CTDE/shared-independent, mask alive/valid, RF cap và fixed head entropy đúng, per-agent masked FP32 Adam không drift momentum UAV chết, replay-invalid critic freeze, V344 sửa Gumbel mask order và RNG global. Tổng CPU selected suite 501 tests.',
'', '## 2. Cách đọc trường trạng thái',
'', '- `CPU_PASS` ở D1–D5 là kết luận lịch sử của domain audit, không phải xác nhận trên GPU hay lại với cùng test khi thay thuật toán sau Track2.',
'- `CPU_PASS_PRODUCTION` hoặc `CPU_CONFIG_PASS_GPU_DEFERRED` của Track 1 phản ánh *phần CPU* pass; thông tin `why_not_full` nói rõ phần chưa làm.',
'- `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED`: code canonical đã có kiểm tra CPU nhưng **không sửa** toàn bộ `learner.py`/`vanilla.py` cũ.',
'- `PARTIAL_CPU_VERIFIED_OPEN`: chỉ một phần được kiểm thử, không được kết luận đã giải quyết triệt để.',
'- `NOT_REPRODUCED` = không có bug RED tái hiện để sửa; `REJECTED` = không áp dụng đề xuất vì xung đột hoặc sai thuật toán. Hai trạng thái này không mặc định là lỗi production đang mở.',
'', '## 3. Danh mục D1–D5: 111/111 dòng gốc (kèm cập nhật Track1 mới nhất)',
]
for x in historical:
    tid=x['bug_id'];tr=by_id.get(tid)
    evidence=x['evidence_paths']
    section+=['',f"### {tid} — {x['audit_title']}",
      '',f"**Domain {x['domain']} · mức độ {x['severity']} · kết luận lịch sử `{x['normalized_status']}`.**" + (f" **Track 1 sau đó: `{tr['state']}`.**" if tr else ''),
      '',f"**Nguồn code:** {x['source_location_original']}",
      '',f"**Nguyên nhân:** {x['root_cause_from_audit']}",
      '',f"**Bản vá/quyết định tại Domain:** {x['patch_or_decision_as_reported']}",
      '',f"**Tại sao chưa sửa hết / giới hạn ở Domain:** {x['reason_remaining_or_not_applied'] or 'Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.'}",
      '',f"**Đường dẫn bằng chứng trực tiếp:** {fmt(evidence)}",
      '',f"**Loại chứng cứ:** `{x['evidence_type']}`. Nguồn chi tiết: `{x['source_report']}`."]
    if tr:
        section+=['',f"**Track 1 cập nhật cách giải quyết:** {tr['done']}",
           '',f"**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** {tr['why_not_full']}",
           '',f"**Track 1 đường dẫn code:** {fmt(tr['source_paths'])}",
           '',f"**Track 1 log:** {fmt(tr['evidence'])}."]
section+=['','## 4. Track 1: đúng đủ 21/21 record tái thẩm định độc lập',
'', 'Bảng này cố ý lặp lại ID D1–D5 ở góc nhìn **Track 1 sau cùng**. Không gộp lịch sử làm mất lần sửa/đánh giá.',
]
for r in track1:
    section+=['',f"### Track 1 {r['id']} — Tier {r['tier']} · `{r['state']}`",
'',f"**Tên lỗi gốc:** {r['original_title']}",
'',f"**Nguyên nhân kiểm toán:** {r['original_cause']}",
'',f"**Thực hiện sửa / quyết định:** {r['done']}",
'',f"**Chưa sửa được/không sửa vì:** {r['why_not_full']}",
'',f"**Source đã kiểm:** {fmt(r['source_paths'])}",
'',f"**Bằng chứng:** {fmt(r['evidence'])}."]
section+=['','## 5. Track 3: Kaggle 2×T4 và đúng đủ 10 giới hạn/nhiệm vụ chưa hoàn thành',
'', 'Nguồn: `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md` và `reference_input/track3_adjudicated.md`.',
'']
for t in track3_limitations:
    section+=['',f"### {t['id']}",'',f"**Tồn đọng nguyên văn:** {t['source_verbatim']}",
     '',f"**Chứng cứ kiểm tra và giới hạn:** {fmt(t['evidence_files'])}",
     '', '**Vì sao chưa tuyên bố FIX:** Không có kết quả gate GPU hoặc hành vi end-to-end mà mô tả trên yêu cầu; phần CPU/estimator không thay thế được phép đo GPU thật. Với giới hạn legacy cần test và ngữ nghĩa baseline riêng.']
# Track3 original implementation report enumerates fourteen concrete fixes in a
# table separate from the ten explicit unresolved constraints. Preserve both.
change_block=source_track3.split('## 3. Từng lỗi phát hiện và sửa RED → GREEN',1)[1].split('## 4.',1)[0]
change_lines=[line for line in change_block.splitlines()
              if line.startswith('|') and not line.startswith('|---') and not line.startswith('| Lỗi')]
assert len(change_lines)==14,len(change_lines)
track3_fixes=[]
for num,line in enumerate(change_lines,1):
    cells=[x.strip() for x in line.strip().strip('|').split('|')]
    assert len(cells)==4,(num,cells)
    title,red,fix,limit=cells
    evidence=[]
    for base in re.findall(r'`([^`]*\.log)`',line):
        path=f'audit/track3/{base}'
        if (ROOT/path).is_file() and path not in evidence:evidence.append(path)
    # The source may say 'Inspect source' instead of a RED log.
    # That is correctly marked SOURCE_REVIEW_ONLY for the corresponding claim.
    if not evidence:
        evidence=['audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md']
    track3_fixes.append(dict(id=f'T3-FIX-{num:02d}',original_row=line,
       original_bug_description=title,prepatch_test_or_source_review=red,
       implemented_fix_claim=fix,remaining_technical_limit=limit,
       evidence_files=evidence,
       evidence_type='LOG_REFERENCED_IN_SOURCE' if any(x.endswith('.log') for x in evidence)
                     else 'SOURCE_REVIEW_ONLY',
       source_report='audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md'))
assert len(track3_fixes)==14
(OUT/'TRACK3_14_IMPLEMENTATION_FIXES_AND_EVIDENCE.json').write_text(
   json.dumps(track3_fixes,ensure_ascii=False,indent=2)+'\n')
section+=['','## 5A. Track 3: đủ 14/14 bản sửa triển khai + RED/GREEN + giới hạn đã ghi nhận',
 '', 'Danh mục 14 hàng lấy nguyên văn từ bảng §3 Track3. Đây là bản triển khai, KHÔNG cộng thành 14 ID lỗi mới vào 142.',
]
for entry in track3_fixes:
    section+=['',f"### {entry['id']} — {entry['original_bug_description']}",
      '', f"**Test RED hoặc kiểm nguồn:** {entry['prepatch_test_or_source_review']}",
      '', f"**Đã sửa:** {entry['implemented_fix_claim']}",
      '', f"**Còn thiếu/chưa chứng minh:** {entry['remaining_technical_limit']}",
      '', f"**Log hoặc source:** {fmt(entry['evidence_files'])}",
      '', f"**Loại bằng chứng:** `{entry['evidence_type']}`. **Nguyên dòng trong Track3:** {entry['original_row']}"]

section+=['','## 6. Track 2: đúng đủ 31/31 mục MATD3/MASAC, kể cả bác bỏ và legacy chưa sửa',
'', 'Nguồn gốc `audit/track2/reference_input/track2_adjudicated.md` được giữ đúng nội dung; mỗi trạng thái sau CPU tách rõ code canonical, V344 production và legacy learner cũ.']
for t in track2:
    section+=['',f"### {t['id']} — `{t['status']}` (phán quyết gốc `{t['adjudicator_verdict']}`)",
    '', f"**Nguyên nhân:** {t['root_cause']}",
    '',f"**Đã sửa/test CPU:** {t['changes_and_cpu_evidence']}",
    '',f"**Còn thiếu / không sửa / không áp dụng bởi:** {t['unresolved_reason']}",
    '', f"**Bằng chứng:** {fmt(t['evidence_files'])}.",
    '',f"**Dòng gốc 2+1 nguyên văn:** {t['original_adjudication_row_unmodified']}"]
section+=['','## 7. Các rào cản xuyên Track phải giải quyết trước khi nghiên cứu GPU và công bố',
'', '1. **Thiếu CUDA hardware/driver**. Gate phản chứng `DEFERRED_NO_CUDA` chứng minh **chưa được phép kết luận GPU PASS**, không chứng minh code GPU sai: `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`. Mọi PHY/MAC event/ACK parity, Warp CUDA + Torch stream, CUDA optimizer, 2xT4 throughput vẫn hoãn.',
'2. **Host sync >0**: `audit/track1/NUMPY_READBACKS_NEW.log` đo 131 Warp `.numpy()` calls qua 2 vector steps CPU (kể cả setup/summaries); chưa chứng minh zero-sync GPU. Cần profiler trên T4 và smoke/long-run.',
'3. **Cùng mã 2 pipeline khác nhau**: `scripts/gpu/train_one_hop_power_v365.py` vẫn dùng `HybridMATD3V344` trên CPU; `baselines_clean/fast_train_eval_2xt4.py` dùng canonical MATD3/MASAC. Tránh gọi mọi đường trainer là đã migrate.',
'4. **Thận trọng với optimizer mới**: `baselines_clean/zero_drift_adam_fp32.py` có state mask đúng CPU so oracle nhưng hiện là custom tensor ops, **không fused**. Cần benchmark để tránh GPU slowdown. Checkpoint Adam kiểu scalar cũ không tự động tương thích với per-agent step vector.',
'5. **VRAM E1024/1M batch2048 chưa đo trên T4**. Theo báo cáo Track3: replay 2.186958GiB, radio SoA 1.438845GiB, tổng 3.625803GiB trước buffers/runtime overhead, cộng preflight dự phòng 3GiB; chưa kiểm chứng OOM trên GPU thật.',
'6. **Full training resume chưa chính xác**: checkpoint lưu model/optimizer nhưng World, ring replay, RNG không cùng snapshot; `exact_resume_supported=False`, do đó không hứa kết quả tiếp tục giống byte.',
'7. **PDR học thật chưa nghiệm thu**: 24/24 controlled stationary packets là baseline network, không phải PDR actor MATD3/MASAC sau train. Cần held-out evaluation có learning.',
'8. **Giới hạn kịch bản cố định**: 6 UAV, 7 radio, 20x20 DS, 1000m, dt1s, 15 target. Mở biến thành 8 UAV/dt khác đòi refactor ABI/checkpoint/observable/paper, không thay số đơn lẻ.',
'9. **Legacy V386 historical failure**: `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log` chứa thất bại UQ8.8 `ds_aoi_eta=0` bị config từ chối; Track1 selected 424 pass và Track2 selected 501 pass không phải full test suite.',
'10. **No bitwise scientific upstream parity**: UavNetSim pinned `c2703f24...` kèm code, BenchMARL/FastTD3/FlashSAC là tham khảo, chưa có GPU run hoặc proof math/source toàn phần. DSDV chỉ so legacy; Neighbor82 đang production.',
'', '## 8. Lưu vết/khôi phục từng bước',
'', '- `audit/domain1`…`audit/domain5`: original domain logs + source fix reports + original results.',
'- `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`: 111/111 hồ sơ lịch sử.',
'- `audit/track1/TRACK1_21_ADJUDICATED_REPORT_VI.md` và `TRACK1_21_STATUS_AFTER_CPU.json`: 21/21 tái thẩm định.',
'- `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md`: 2×T4 pipeline + 10 giới hạn.',
'- `audit/track2/TRACK2_ALL_31_DETAILED_REPORT_VI.md` và `TRACK2_31_STATUS_AFTER_CPU.json`: 31/31 algorithm.',
'- `audit/end_to_end/ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.json` và `.csv`: 163/163 record, trạng thái, nguyên nhân, vì sao chưa sửa, log.',
'- `audit/end_to_end/UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json`: 142 mã duy nhất, ưu tiên Track1 cho ID D* và Track2 cho T2*.',
'- `audit/end_to_end/TRACK3_10_LIMITATIONS_WITH_EVIDENCE.json`: 10 giới hạn Track3.',
'- `audit/end_to_end/TRACK3_14_IMPLEMENTATION_FIXES_AND_EVIDENCE.json`: 14 hàng sửa đổi Track3, RED/Green và giới hạn.',
'- `audit/end_to_end/VERIFY_CONSOLIDATED_ZIP.py`: xác minh source hash toàn bộ, 163/142, ZIP 111+21+31 và submodule.',
'', '## 9. Độ tin cậy bằng chứng / giới hạn hệ thống',
'', '- Mã nguồn và test đã chạy là các tệp hiện hữu trong ZIP; *CPU PASS* là kiểm tra hành vi trên CPU được chọn.',
'- Với 6 mã `SOURCE_REVIEW_ONLY` tại Domain, không có test log trực tiếp **tại giai đoạn đó**; nếu Track1 có log tương ứng thì được ghi rõ riêng, không sửa lại lịch sử.',
'- GPU driver không có là nguyên nhân khách quan **chưa thể kiểm CUDA**, nhưng không phải bằng chứng rằng lỗi CUDA không thể sửa bằng code.',
'- Việc chọn chưa sửa các ABI legacy/dt/grid là **quyết định giữ reproducibility/scope**, không phải khẳng định về mặt kỹ thuật bất khả thi.',
'- Các nhận định của 2+1 là bản nguồn do người dùng cung cấp; việc đối chiếu code/test hiện tại là tự kiểm duyệt bằng một mô hình, không phải bài phản biện độc lập đã xuất bản.',
'']
(OUT/'BAO_CAO_DAY_DU_TU_DAU_DEN_CUOI_111_21_31_TRACK3_10_VI.md').write_text('\n'.join(section),encoding='utf8')

start=f'''# V394 — Một gói FULL SOURCE / FULL AUDIT (KHÔNG BỎ SÓT)

> Đọc đầu tiên: `audit/end_to_end/BAO_CAO_DAY_DU_TU_DAU_DEN_CUOI_111_21_31_TRACK3_10_VI.md`.

- **163 lượt đánh giá** = 111 domain lịch sử + 21 tái thẩm định Track1 (cùng ID) + 31 Track2; **142 mã vấn đề duy nhất**. **Track3** kèm 14 hàng sửa đổi và 10 mục chưa nghiệm thu, không tính vào mã 142.
- Toàn bộ **source code** mới nhất ở `uav_network/`, `scripts/`, `research/`, `baselines_clean/`, `tests/`, `third_party/UavNetSim/` (upstream pinned), 13-cell Kaggle T4 notebook và nhiều thư mục chức năng khác; đọc danh sách đầy đủ trong `SOURCE_GIT_TRACKED_PATHS.txt`.
- Từ lúc kiểm toán Miền 1–5 đến Track1, Track3, Track2 đều có **patches, logs, nguyên nhân, lý do chưa fix, bằng chứng**. File manifest `SOURCE_SHA256_MANIFEST.txt` xác nhận từng byte.
- **501 CPU PASS + 144 subtests PASS trên bộ hồi quy chọn**; không khẳng định all-suite/GPU PASS. Không có CUDA driver trên Sandbox. Một test V386 eta0 fail ở wide suite lịch sử đã được nêu trong báo cáo.
- **Production là Neighbor82, KHÔNG DSDV**. DSDV chỉ giữ để tham chiếu lịch sử.
- Canonical MATD3/MASAC Track2 ở `baselines_clean/`; trainer V365 cổ điển vẫn dùng `HybridMATD3V344`, không đồng nhất hai pipeline.
- **Điều chưa sửa**: phải đọc cả `why_unfixed_partial_or_rejected` ở JSON 163 records và Track3 10 limits. Các quyết định `REJECTED` và `NOT_REPRODUCED` không phải code bug đã chứng minh.

## Bố cục chính

1. `audit/end_to_end/BAO_CAO_DAY_DU_TU_DAU_DEN_CUOI_111_21_31_TRACK3_10_VI.md` — báo cáo **từng mục** bằng tiếng Việt.
2. `audit/end_to_end/ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.json` / `.csv` — bảng đầy đủ **163** bản ghi.
3. `audit/end_to_end/UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json` — **142** ID, hiển thị kết luận mới nhất cho D*.
4. `audit/end_to_end/TRACK3_10_LIMITATIONS_WITH_EVIDENCE.json` — **10** giới hạn Track3, và `TRACK3_14_IMPLEMENTATION_FIXES_AND_EVIDENCE.json` — **14** hàng sửa đổi Track3.
5. `audit/master_domains_1_to_5/` và `audit/domain1..domain5/` — lần kiểm toán Miền 1–5, 111 kết luận và bằng chứng.
6. `audit/track1/` — 21 kết luận 2+1, full CPU pass / GPU deferred gate.
7. `audit/track3/` — FP32 1M replay, 2×T4, Kaggle notebook, CPU smoke và memory estimator.
8. `audit/track2/` — MATD3/MASAC, test toán học và lý do legacy chưa migrate.
9. `audit/end_to_end/VERIFY_CONSOLIDATED_ZIP.py` — tự kiểm 142/163 + hash ZIP.
10. `audit/end_to_end/ENVIRONMENT_GPU_GATE_EVIDENCE.json` — 0 NVIDIA GPU ở thời điểm đóng gói.

## Phạm vi và quyết định

Phiên bản kết hợp kế thừa commit Track1 `72147009...`, Track3 `03adab89...`, Track2 `693c23a9...`, trên branch `audit/v394-track2-matd3-masac-cpu-20261211`. Gói này thêm **báo cáo hợp nhất**, không thay đổi logic học/PHY/MAC so với Track2 đã pass CPU.

Không chứa `.git` object database/checkpoints `.pt` và training media (giữ ZIP <45 MiB). Có `GIT_HISTORY_TRACK1_TO_TRACK2.txt`, full current Git-tracked files, original adjudication markdown, test logs và patches để phục hồi/đọc từng bước.
'''
(ROOT/'V394_ALL_TRACKS_FROM_START_TO_FINISH_START_HERE.md').write_text(start,encoding='utf8')

hist=subprocess.run(['git','log','--pretty=format:%H | %ad | %s','--date=iso','-n','28'],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,check=True).stdout
(OUT/'GIT_HISTORY_TRACK1_TO_TRACK2.txt').write_text('V394 code ancestry (not a .git object database):\n'+hist+'\n',encoding='utf8')
assert len(section)>2000,len(section)
print('GENERATED 163 RECORDS, 142 UNIQUE ISSUES, 10 TRACK3 LIMITATIONS')
print('HISTORICAL ONLY SOURCE REVIEW',source_only)
print('SUMMARY',json.dumps(summary,ensure_ascii=False)[:1650])
print('REPORT_KIB',round((OUT/'BAO_CAO_DAY_DU_TU_DAU_DEN_CUOI_111_21_31_TRACK3_10_VI.md').stat().st_size/1024,2))
