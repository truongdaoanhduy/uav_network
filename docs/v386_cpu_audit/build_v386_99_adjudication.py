#!/usr/bin/env python3
"""Per-claim provenance: never promote auditor's fix sketch to verified code."""
from __future__ import annotations
import csv,re,json,collections
from pathlib import Path
HERE=Path(__file__).resolve().parent
SRC=HERE/'ORIGINAL_AUDIT/01_ALL_CONFIRMED_ISSUES_MATRIX_V385.csv'
PLANS={d:(HERE/f'ORIGINAL_AUDIT/04_synthesized_root_cause_fixes/domain{d}_synthesized_fix_plan.md').read_text() for d in ('W1','W2','W3','W4','W5')}
# Status codes are intentionally limited to cases whose exact code/test is in
# this tree. The remaining 99-audit claims are NOT silently counted as fixed.
FIXED={
 'W1-C01':('Funded-only IDLE exemption; exclude preflight retirees and no-listen worlds','005_W1_C01_initial.log;007_W4_C02_actual_learning_smoke.log'),
 'W1-C02':('RoOftop FP32 PHY ray sorted by canonical unordered endpoints, no change to A2A modes 0/1/2/4','014_W3_C07_ROOF_RED.log;015_W3_C07_ROOF_GREEN.log;016_W3_C07_2048_WORLD_GREEN.log'),
 'W1-C04':('Coverage denominator changed to count of episodes with defined coverage','010_W5_COVERAGE_RED.log;011_W5_COVERAGE_GREEN.log'),
 'W1-C07':('HELLO and DATA frame airtime classification independent of learned-power flags','001_W1_C07_RED.log;002_W1_C07_GREEN.log;024_W1_C07_E2E_CLASSIFICATION_GREEN.log'),
 'W2-C01':('Distinct per-key episode metric observation counts; checkpoint state retains counts','010_W5_COVERAGE_RED.log;011_W5_COVERAGE_GREEN.log;012_W5_COVERAGE_checkpoint_GREEN.log'),
 'W2-C03':('IDLE discount only funded listened RF; exclusion for retired/failed worlds','005_W1_C01_initial.log;007_W4_C02_actual_learning_smoke.log'),
 'W3-C01':('ACK victim clears matching own-source pending snapshot, forbids DIFS/BACKOFF/SIFS eviction','008_W3_C01_RED.log;009_W3_C01_GREEN.log'),
 'W3-C07':('Reproduced mode-3 roof diffraction reciprocity FP32 and canonicalized endpoint arithmetic','014_W3_C07_ROOF_RED.log;015_W3_C07_ROOF_GREEN.log;016_W3_C07_2048_WORLD_GREEN.log'),
 'W3-C17':('No ACK DATA eviction in MAC DIFS/BACKOFF/SIFS; in-flight active slot preserved','008_W3_C01_RED.log;009_W3_C01_GREEN.log'),
 'W3-C20':('NumPy blackout guard outside grid matches Warp Manhattan mode','020_W3_C20_RED.log;021_W3_C20_GREEN.log'),
 'W4-C10':('Funded IDLE and preflight retirement exemption fixed','005_W1_C01_initial.log;007_W4_C02_actual_learning_smoke.log'),
 'W5-C04':('Free-IDLE subsidy constrained by funded listened air-time; energy reward uses actual debit','005_W1_C01_initial.log;007_W4_C02_actual_learning_smoke.log'),
}
PARTIAL={
 'W1-C09':('Trainer uses funded radio per UAV and no virtual negative propulsion; not claiming every legacy energy branch','003_W4_C02_RED.log;004_W4_C02_GREEN.log;007_W4_C02_actual_learning_smoke.log'),
 'W1-C17':('Neighbor82 ACK eviction now invalidates pending; PDR offer loss deliberately stays counted; full routing audit open','008_W3_C01_RED.log;009_W3_C01_GREEN.log'),
 'W2-C02':('Coverage checkpoint counts corrected; post-reset neighbor metrics still not independently audited','011_W5_COVERAGE_GREEN.log;012_W5_COVERAGE_checkpoint_GREEN.log'),
 'W3-C18':('Fixed HELLO/DATA airtime attribution when learning flag off; source ack power init override not audited','001_W1_C07_RED.log;002_W1_C07_GREEN.log;024_W1_C07_E2E_CLASSIFICATION_GREEN.log'),
 'W4-C02':('Actual radio debit and funded listen pro-rata; mission/endurance audited in bounded CPU pilots, not all battery corner-cases','003_W4_C02_RED.log;004_W4_C02_GREEN.log;017_W4_C02_ENDURANCE_SMOKE.log'),
 'W4-C03':('UQ8.8 reward branch reads /256 when raw_count false; r2 repeat/latch and truth-vs-observation is research choice','018_W5_UQ88_RED.log;019_W5_UQ88_GREEN.log'),
 'W4-C16':('ACK airtime attribution repaired; full PA cache/current power consistency requires independent mode2 trace','001_W1_C07_RED.log;002_W1_C07_GREEN.log;024_W1_C07_E2E_CLASSIFICATION_GREEN.log'),
 'W5-C02':('UQ8.8 scaling corrected in legacy reward; r2 threshold recross/unlatched policy unchanged pending objective definition','018_W5_UQ88_RED.log;019_W5_UQ88_GREEN.log'),
 'W5-C05':('Coverage denominator fixed, but gcs_tp vs active-state semantics not proven','010_W5_COVERAGE_RED.log;011_W5_COVERAGE_GREEN.log'),
 'W5-C14':('UQ8.8 count /256 corrected in mission_v288; AoI age discount and MAC delivery are still separate incomplete model','018_W5_UQ88_RED.log;019_W5_UQ88_GREEN.log'),
 'W5-C15':('Per-world IDLE discount funded-only; UAV dead in power mean still untested','005_W1_C01_initial.log'),
}

all_rows=list(csv.DictReader(SRC.open(encoding='utf-8-sig',newline='')))
assert len(all_rows)==99 and len(set(row['ID'] for row in all_rows))==99

def closest_plan_text(domain:str,issue:str)->str:
    src=PLANS[domain]
    compact=issue.replace('V385-','')
    matches=list(re.finditer(r'(?m)^#{2,6} .+$',src))
    choices=[]
    for k,m in enumerate(matches):
        title=m.group(0)
        if re.search(r'(?<![A-Za-z0-9])'+re.escape(issue)+r'(?![0-9])',title) or re.search(r'(?<![A-Za-z0-9])'+re.escape(compact)+r'(?![0-9])',title):
            choices.append((k,m))
    if not choices:
        match=re.search(re.escape(issue),src)
        if match is None:match=re.search(re.escape(compact),src)
        return re.sub(r'\s+',' ',src[match.start():match.start()+1150])[:950] if match else 'Không tìm thấy phương án riêng theo ID; xem file synthesis và arbiter gốc.'
    ix,m=choices[0]
    end=len(src)
    for n in matches[ix+1:]:
        if len(n.group(0).split(' ',1)[0])<=len(m.group(0).split(' ',1)[0]):
            end=n.start();break
    result=src[m.start():end]
    result=re.sub(r'```.*?```','[code proposal exists inside original V385 audit ZIP]',result,flags=re.S)
    return re.sub(r'\s+',' ',result).strip()[:1050]

SCIENCE={'W4-C03','W4-C09','W5-C01','W5-C02','W5-C03','W5-C06','W5-C07','W5-C10','W4-C13','W3-C03','W3-C21','W4-C01'}
for r in all_rows:
    key=r['ID'].replace('V385-','');d=r['Domain']
    status,change,proof=('NOT_INDEPENDENTLY_VERIFIED','No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU.','No exact V386 RED/GREEN test for this ID.')
    if key in FIXED:status,change,proof='CPU_FIX_REPRODUCED',*FIXED[key]
    elif key in PARTIAL:status,change,proof='PARTIAL_CPU_FIX',*PARTIAL[key]
    extra=''
    if key in SCIENCE:
        extra=('Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, '
               'or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs.')
    elif r['Reachability']=='LEGACY':
        extra='Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline.'
    else:
        extra='Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix.'
    r.update(V386_Adjudication=status,V386_Fix_Applied=change,V386_Evidence_Logs=proof,
        V386_Why_Not_Closed='' if status=='CPU_FIX_REPRODUCED' else extra,
        V386_Original_Plan_File=f'ORIGINAL_AUDIT/04_synthesized_root_cause_fixes/domain{d}_synthesized_fix_plan.md',
        V386_Auditor_Proposed_Method=closest_plan_text(d,r['ID']),
        V386_Verification_Limit='CPU-only Warp. No GPU parity; no 20k-episode multi-seed convergence; source allegations not treated as established facts.')

out=HERE/'99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv'
with out.open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
counts=collections.Counter(r['V386_Adjudication'] for r in all_rows)
(HERE/'V386_AUDIT_COUNTS.json').write_text(json.dumps(dict(counts),indent=2))
lines=['# Báo cáo nguyên nhân 99 cáo buộc V385 — kết quả V386 CPU','',
       '**Bảng gốc 99 dòng của người kiểm toán không tự chứng minh rằng 99 lỗi là thật.** Chỉ RED/GREEN mới được xếp FIX; các khác biệt mục tiêu nghiên cứu không tự động đổi code.','',
       f'## Phân loại: {dict(counts)}','',
       'Nguồn nguyên văn: `ORIGINAL_AUDIT/` và các tệp kế hoạch 5 miền; bản này gắn từng phát hiện với source, khả năng tiếp cận, hướng sửa do auditor đề xuất và **giới hạn bằng chứng**.','']
for r in all_rows:
    lines += [f'## {r["ID"]}: {r["Title"]}', '',
        f'- **V385 auditor:** {r["Severity"]}, {r["Reachability"]}, `{r["V385_Status"]}`.',
        f'- **Vị trí tác giả chỉ ra:** {r["File_Location"]}.',
        f'- **Phương án trong ZIP gốc:** {r["V386_Auditor_Proposed_Method"]}.',
        f'- **Trạng thái kiểm chứng V386:** `{r["V386_Adjudication"]}`.',
        f'- **Đã sửa/đã làm:** {r["V386_Fix_Applied"]}.',
        f'- **Bằng chứng:** {r["V386_Evidence_Logs"]}.',
        f'- **Chưa đóng vì:** {r["V386_Why_Not_Closed"]}.','']
(HERE/'99_ISSUE_ROOT_CAUSES_ACTIONS_AND_OPEN_GAPS_V386.md').write_text('\n'.join(lines))
print('99 issue verdicts',dict(counts),'report size',out.stat().st_size)
