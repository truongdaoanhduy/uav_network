#!/usr/bin/env python3
"""Evidence-first 97-claim V387 adjudication. Never auto-trust audit status."""
from pathlib import Path
from collections import Counter
import csv,json,re
D=Path(__file__).resolve().parent
SOURCE=D/'ORIGINAL_AUDIT/01_ALL_CONFIRMED_ISSUES_MATRIX_V386.csv'
issues=list(csv.DictReader(SOURCE.open(encoding='utf-8-sig',newline='')))
assert len(issues)==97 and len(set(r['Issue_ID'] for r in issues))==97

# A verdict means the *tested statement* only, NOT comprehensive parity or
# resolution of every sub-claim bundled under one auditor ID.
FIX={
'X1-C01':('PHY FP32 reciprocal in all 0..4 obstacle models; endpoint canonical physical coordinates','011_x3_c02_RED.log;012_x3_c02_GREEN.log'),
'X1-C02':('ACK power zero inherits baseline; PA efficiency shared; signed flight residual preserved','003_x1_c02_RED.log;004_x1_c02_GREEN.log'),
'X1-C03':('IDLE exemption scales with battery-funded fraction, never includes RX premium','005_x4_c01_RED.log;006_x4_c01_GREEN.log'),
'X1-C05':('Protect contending queue head, not whole DIFS/BACKOFF radio; enable safe tail DATA eviction for ACK','024_x3_c01_RED.log;025_x3_c01_GREEN.log'),
'X1-C06':('Migrate old checkpoint episode counts; fix null target-free coverage key with explicit approximation flag','001_x2_c03_RED.log;002_x2_c03_GREEN.log'),
'X2-C01':('Report negative flight residual as signed; detect non-conservation instead of clamping it away','003_x1_c02_RED.log;004_x1_c02_GREEN.log'),
'X2-C02':('Remove magic 5 PA slope, inherit fallback RF ACK when zero','003_x1_c02_RED.log;004_x1_c02_GREEN.log'),
'X2-C03':('Legacy state missing counts no longer KeyError; episode state migrates defensively','001_x2_c03_RED.log;002_x2_c03_GREEN.log'),
'X2-C04':('Metric mean_target_coverage always present, nullable for no targets','001_x2_c03_RED.log;002_x2_c03_GREEN.log'),
'X3-C01':('ACK full-queue tail eviction works in DIFS/BACKOFF including GCS while preserving contending head','024_x3_c01_RED.log;025_x3_c01_GREEN.log'),
'X3-C02':('Confirmed 4/5 modes lost reciprocity at known rect; canonical physical-ray endpoint ordering','011_x3_c02_RED.log;012_x3_c02_GREEN.log'),
'X4-C01':('Funded IDLE credit no longer refunds decoded RX power on low battery','005_x4_c01_RED.log;006_x4_c01_GREEN.log'),
'X5-C07':('Active UAV-only HELLO/DATA mean and max RF values; dead P_MIN placeholders excluded','020_x5_c15_RED.log;021_x5_c15_GREEN.log;026_final_actual_matd3_cpu_v387.log'),
}
PARTIAL={
'X1-C07':('ACK/PA split and funded idle corrected, but per-frame HELLO/DATA extra PA under low-battery and every legacy kernel not proved','004_x1_c02_GREEN.log;006_x4_c01_GREEN.log'),
'X1-C08':('Neighbor82 reward latch prevents repeat crossing; AoI exp decay across UQ8.8/packet age not implemented','007_x5_c02_RED.log;008_x5_c02_GREEN.log'),
'X1-C09':('X2-C06 reset metrics and X5-C07 active-only RF metrics now have bounded tests; original 97 audit classification was inaccurate','022_x2_c02_target_GREEN.log;021_x5_c15_GREEN.log'),
'X2-C06':('Saved completed-episode GCS counters before reset and checkpoints aggregate; no full 20k episode multi-seed PDR proof','022_x2_c02_target_GREEN.log;023_x2_c02_x5_c15_GREEN.log'),
'X2-C07':('Active-only RF power mean fixed; active_uav_seconds timestep/exhaustion attribution requires separate stress test','020_x5_c15_RED.log;021_x5_c15_GREEN.log'),
'X2-C15':('Dead-only actor/Adam masked; alpha clamps; dead next-state entropy bonus zero. Mixed-agent long-run/AMP parity not exhaustive','016_x2_c15_RED.log;017_x2_c15_GREEN.log;027_x2_c15_next_entropy_RED.log;028_x2_c15_next_entropy_GREEN.log'),
'X3-C04':('Work-conserving peer quota fixed and 17 CPU tests pass. Alleged missing ACK/inflight filter was incorrect: already in _pack_pending_entry_v276; active packet trace untested','009_x3_c04_RED.log;010_x3_c04_GREEN.log'),
'X4-C07':('Opt-in once-per-cell latch Neighbor82 prevents oscillation; legacy Zhang repeated-crossing kept, AoI reset still requires paper ablation','007_x5_c02_RED.log;008_x5_c02_GREEN.log'),
'X4-C10':('Signed flight residual and ACK fallback fixed. Remaining Kahan and battery_comp reset not yet independently reproduced and fixed','003_x1_c02_RED.log;004_x1_c02_GREEN.log'),
'X5-C01':('NEW opt-in bounded GCS-delivered DS information gain, peer gossip=0, real MATD3 CPU smoke passed. Research objective differs from Zhang, convergence not demonstrated','013_x5_c01_RED.log;014_x5_c01_GREEN.log;026_final_actual_matd3_cpu_v387.log'),
'X5-C02':('Opt-in once-per-cell latch fixed oscillation; intentional NO truth gate to preserve belief-based Zhang objective; research design difference','007_x5_c02_RED.log;008_x5_c02_GREEN.log'),
'X5-C03':('Tested telemetry: r2 moved to local information component 0, not delivered component 1 NOR radio/airtime component 6; global reward vs GCS-only remains research choice','018_x5_c03_RED.log;019_x5_c03_GREEN.log'),
'X5-C04':('Proportional idle funding fixed in Neighbor82 trainer; legacy train_joint_radio path not updated','005_x4_c01_RED.log;006_x4_c01_GREEN.log'),
'X5-C18':('Completed GCS rows archived before auto-reset, bounded aggregate included in metrics and checkpoint; long-run cutoff cohort maturation still not proved','022_x2_c02_target_GREEN.log;023_x2_c02_x5_c15_GREEN.log'),
}
OTHER={
'X3-C03':'Union TX must be computed from actual main/ACK start/end timestamps; the current additive TX airtime is insufficient to infer a true half-duplex union. Upstream SimPy ACK sidecar overlap is a separate model, not a source-pinned equivalence; source trace before patch.',
'X4-C02':'Same RX listen union ambiguity as X3-C03. No defensible replacement such as max(main_us,ack_us) without interval provenance.',
'X4-C21':'An omniscient centralized reward under CTDE and a decentralized Actor observation are not the same assertion. GCS-only reward is an explicit study goal and needs paired ablation.',
'X3-C10':'UavNetSim PHY ACK sidecar overlap is a known upstream modeled behavior. Changing half-duplex would require a separate simulation mode and parity proof.',
'X5-C08':'Xue AoI-DS switch materially changes the scientific objective; require control/experimental ablation before default setting.',
'X3-C19':'A DATA evicted on queue full is an application delivery failure; removing it from offered PDR denominator inflates apparent success. Scientific cohort policy must be decided before code.',
'X5-C05':'UQ8.8 /256 legacy V386 fix valid, but age-weighted evidence and e2e gain telemetry require frame-age source and separate CPU proof.',
'X2-C17':'Dead power canonical representation and MATD3 actor gradients remain unverified; fixing MASAC alone does not establish MATD3 parity.',
'X3-C05':'Radio ID fairness cannot be claimed until simultaneous-event scheduler trace demonstrates deterministic tie bias and fairness metric is defined.',
'X4-C03':'Collision with already-dead UAV and postflight battery state require a model-specific safety rule; do not silently alter Zhang penalties without an exact collision repro.',
'X3-C12':'Do not change UQ8.8 ledger comparator to floating-age baseline without replaying precise packet vintage transitions; proposed EWMA parity not verified.',
'X4-C04':'Quadratic penalty code path not reproduced in active no-shield mode this turn; paper vs project swept penalty contract needs paired test.',
'X5-C11':'Need actual Neighbor82 control-queue failure trace and metrics provenance before claiming corruption; not validated.',
'X1-C04':'Legacy joint-radio pilot still uses older energy/reward/mask; V387 only patches active one-hop path. No legacy repair claimed.',
}
plans={k:(D/f'ORIGINAL_AUDIT/04_synthesized_root_cause_fixes/domain{k}_synthesized_fix_plan.md').read_text() for k in 'X1 X2 X3 X4 X5'.split()}

def proposed(id,domain):
    src=plans[domain];m=re.search(re.escape(id),src)
    if not m:return 'No ID-specific text found in included audit fix-plan. Consult raw phase reports.'
    start=max(0,m.start()-55);end=min(len(src),m.end()+1100)
    return re.sub(r'\s+',' ',src[start:end]).strip()[:1100]

for row in issues:
    id=row['Issue_ID']
    if id in FIX:
        status='CPU_FIX_REPRODUCED';action,evidence=FIX[id];open_reason='Not a guarantee of GPU equivalence or long-horizon convergence.'
    elif id in PARTIAL:
        status='PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE';action,evidence=PARTIAL[id];open_reason='Only the described sub-claim was reproduced/treated; additional code, model parity or ablation issues remain.'
    else:
        status=('RESEARCH_DESIGN_UNDECIDED' if row['Bug_Class'].startswith('RESEARCH_DESIGN') else 'NOT_INDEPENDENTLY_VERIFIED')
        action='No code fix claimed for this exact allegation in V387.'
        evidence='No exact V387 RED/GREEN case; original 97-claim audit documentation is a hypothesis, not CPU proof.'
        open_reason=OTHER.get(id,'Requires explicit active or legacy CPU counterexample, source/paper objective verification, proposed patch trial and focused regression; no supported claim of correction yet.')
    row.update(V387_Verdict=status,V387_Action=action,V387_Evidence=evidence,
        V387_Root_Cause_or_Why_Open=open_reason,
        V387_Auditor_Proposed_Method=proposed(id,row['Domain']),
        V387_Research_Parity_Limit='CPU-only Warp; no CUDA; no 20k episode multi-seed convergence; global belief vs GCS delivery ablation unresolved.',
        V387_Source_Audit_Path='ORIGINAL_AUDIT/01_ALL_CONFIRMED_ISSUES_MATRIX_V386.csv')

p=D/'97_ISSUE_V387_EVIDENCE_ADJUDICATION.csv'
with p.open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(issues[0]));w.writeheader();w.writerows(issues)
counts=Counter(x['V387_Verdict'] for x in issues)
(D/'97_ISSUE_V387_VERDICT_COUNTS.json').write_text(json.dumps(dict(counts),indent=2,ensure_ascii=False))
lines=['# V387 — 97 mã kiểm toán V386, phán quyết dựa trên CPU','',
       '**Không suy ra 97 lỗi đã được sửa.** Các mã có thể trùng cùng một nguyên nhân trên 5 miền. Trạng thái auditor đã xác nhận khác với *độc lập tái hiện bằng CPU*.','',
       f'Bảng tổng hợp: **{json.dumps(dict(counts),ensure_ascii=False)}**.',
       '',
       'V387 giữ 34 file ZIP audit gốc nguyên byte trong `ORIGINAL_AUDIT/` và cả ZIP nguyên bản. Bảng CSV gắn đầy đủ severity, code bug vs research design, phương pháp auditor, bằng chứng CPU hoặc nguyên nhân chưa đóng.','']
for row in issues:
    lines.extend([f'## {row["Issue_ID"]}: {row["Title"]}','',
        f'**Báo cáo gốc**: {row["Severity"]} / {row["Bug_Class"]} / {row["Reachability"]}, trạng thái V386 `{row["V386_Status"]}`.',
        f'**Source auditor chỉ ra**: {row["File_Line"]}.',
        f'**Giả thuyết nguyên nhân**: {row["Root_Cause"]}.',
        f'**Cách auditor đề nghị sửa**: {row["V387_Auditor_Proposed_Method"]}.',
        f'**Kiểm toán độc lập V387**: `{row["V387_Verdict"]}`. {row["V387_Action"]}.',
        f'**Bằng chứng CPU**: {row["V387_Evidence"]}.',
        f'**Còn mở vì sao**: {row["V387_Root_Cause_or_Why_Open"]}.',''])
(D/'97_ISSUE_V387_CAUSES_TESTS_FIXES_AND_GAPS.md').write_text('\n'.join(lines),encoding='utf-8')
print('97-ISSUE VERDICTS',dict(counts),'csv',p.stat().st_size,'report', (D/'97_ISSUE_V387_CAUSES_TESTS_FIXES_AND_GAPS.md').stat().st_size)
