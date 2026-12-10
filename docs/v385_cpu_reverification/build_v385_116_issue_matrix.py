#!/usr/bin/env python3
"""Independent, bounded adjudication of 116 V382 claims on V385 working source.

Do not turn V382 plans into verified findings. Each row retains original
context, exact source references, offered fix text, and a stated proof gap.
"""
from __future__ import annotations
import csv, re, zipfile, json, collections
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'116_ISSUE_V384_INPUT.csv'
AUDIT=Path('/home/aduy/Downloads/V382_DEEP_AUDIT_ROOT_CAUSES_AND_FIXES_20261210.zip')
ZIP_PATH='04_synthesized_root_cause_fixes/domain{d}_synthesized_fix_plan.md'
FIXES={
 'V382-V1-C09':('PARTIAL_OR_CONTESTED','V345 preflight rejects batch_size > min(4096, envs*steps), but V338 and satellite launchers metadata/input constraints are still not audited','tests/test_v385_wave1_red.py::test_v1_c09_joint_pilot_rejects_impossible_batch_before_world_creation','V345 missing impossible-batch preflight; source V380 already had warmup units'),
 'V382-V2-C24':('FIX_REPRODUCED_CPU','Target MATD3 BN running_mean/var use tau Polyak, integer counters copy; both Actor and Critic','tests/test_v385_reward_and_bn_red.py::test_v2_c24_target_bn_float_stats_follow_polyak_and_integer_counter_copy','Before patch target BN running statistics copy_ source unconditionally, undermining target smoothing'),
 'V382-V5-C06':('FIX_REPRODUCED_CPU','Active Neighbor82 now normalizes previous power by actual cap .1 W; legacy .5 W default retained','tests/test_v385_wave1_red.py::test_v5_c06_neighbor82_power_ceiling_maps_its_full_action_range','Actor observation used hard-coded 0.5 W scale while learned action max power .1 W'),
 'V382-V2-C15':('PARTIAL_OR_CONTESTED','In Neighbor82 active reward, per-world pre-step alive IDLE baseline exempted from auxiliary energy penalty; energy battery still charged. Behavioral exploit not ruled out multi-seed.','tests/test_v385_reward_and_bn_red.py::test_v2_c15_energy_reward_ignores_unavoidable_idle_drain_but_charges_tx','Unavoidable static radio IDLE draw was linearly penalized and encourages premature UAV death; fixed one shaping component only'),
 'V382-V3-C18':('PARTIAL_OR_CONTESTED','Custom E2E ACK can evict latest nonactive DATA when queue full; protects active slot; Source hop PHY ACK unchanged. Hardcoded 6/timestamp issues unaddressed.','tests/test_v385_ack_full_queue.py','Original MAC queue always dropped E2E ACK when full even if nonactive DATA available, causing pending watermark stall'),
 'V382-V4-C10':('PARTIAL_OR_CONTESTED','Neighbor82 obstacle3 uses sentinel (1,1,1) and nearest-edge ranking; legacy V332 remains frozen; peer-dead FoV filtering and paper semantics open.','tests/test_v385_active_obstacle_edge.py','Legacy (0,0,0) padding equals valid centered obstacle; center ranking differs from edge distance recognition'),
 'V382-V5-C07':('PARTIAL_OR_CONTESTED','Neighbor82 obstacle sentinel now (1,1,1), no empty/center alias; full 3D occlusion semantics not proven, remains a separate sensing model choice.','tests/test_v385_active_obstacle_edge.py','The same zero-padding ambiguity as V4-C10 occurs in actor observation; midpoint semantic detection without occlusion is deliberately an abstract sensor.'),
}
SPECIAL_UNFIXED={
 'V382-V3-C09':'Global same-time event ordering per SimPy requires differential event traces and Warp schedule redesign; changing this without source-matched ordering would invalidate UavNetSim parity. No isolated RED reproducer was completed.',
 'V382-V3-C10':'Pinned UavNetSim implements independent PHY ACK sidecars. Universal half-duplex prohibition would deliberately diverge from source; must specify separate physical MAC mode and test against source.',
 'V382-V3-C24':'128 random 3-node/rectangle Warp CPU adversarial samples were exactly symmetric before changes (test_v385_wave1_red.py); allegation not independently reproduced; additional tangency/Ulp boundary case needed.',
 'V382-V4-C06':'Swept collision penalty currently an explicit opt-in; enabling for default Zhang changes reward model versus frozen Eq29–32 endpoint policy. Needs user-defined physics policy and held-out control ablation.',
 'V382-V5-C01':'Continuous genuine sensor revisits increment raw positive/negative counts. Permanent anti-spam latch would change Zhang Eq28 scientific objective; define novel-information credit policy explicitly and ablate.',
 'V382-V5-C02':'Zhang Eq28 rewards threshold crossings (not known truth); permanent truth/latch patch from V382 cannot claim paper fidelity. Need separate objective and multi-seed falsification tests.',
 'V382-V5-C03':'Packet novelty, information novelty and threshold-crossing reward are distinct; preventing legitimate new measurements requires a formal application reward objective rather than generic dedup.',
 'V382-V4-C20':'UavNetSim source ACK sidecar is not physical exclusive RF transceiver; V384 RX union fixes energy model only. Half-duplex model remains science-specific.',
 'V382-V3-C15':'GPU/CUDA parity cannot be established from CPU-only Warp sandbox; needs CUDA driver, Nsight timing, memory and source packet trace.',
 'V382-V5-C09':'Current code already bounds obs[11] with min(1), obs[12] denominator accounts 6×400×7, and obs[13] <=6/7; specific >1 reproduction missing. Remaining 3D constant-mask claim requires stochastic mode proof.',
}

def heading_chunk(source:str,identifier:str)->tuple[bool,str]:
    domain=re.search(r'V382-(V\d)-C(\d+)',identifier).group(1)
    compact=identifier.replace('V382-','')
    headers=list(re.finditer(r'(?m)^(#{2,4})\s+(.+)$',source))
    # Match heading with code token or bracket, not an arbitrary table mention.
    aliases=(identifier,compact)
    choices=[]
    for i,h in enumerate(headers):
        title=h.group(2)
        for token in aliases:
            if re.search(r'(?<![A-Za-z0-9])'+re.escape(token)+r'(?![0-9])',title):
                # Prefer exact issue section over matrix/combined headings.
                score=2 if title.lstrip('`[ ').startswith(token) else 1
                choices.append((score,h,i))
                break
    if not choices:
        first=source.find(identifier)
        if first<0:first=source.find(compact)
        return (first>=0,source[max(0,first-100):first+1200] if first>=0 else '')
    score,h,i=max(choices,key=lambda a:(a[0],-a[1].start()))
    end=len(source)
    for after in headers[i+1:]:
        if len(after.group(1))<=len(h.group(1)):
            end=after.start();break
    return (True,source[h.start():end])

def brief_plan(chunk:str)->str:
    if not chunk:return 'No issue-specific method in V382 synthesized plan; see arbiter/original source.'
    # Target the synthesized method, not a long diff or proposed unverified test.
    for marker in ('**Bản vá hợp nhất','**Hợp nhất','### 2. Bản vá hợp nhất','- **Quyết định hợp nhất','- **Phương án','- **Bản vá'):
        i=chunk.find(marker)
        if i>=0:
            part=chunk[i:i+1850]
            break
    else:part=chunk[:1450]
    part=re.sub(r'```(?:diff|python|bash|yaml|json)?.*?```','[code diff in original V382 ZIP]',part,flags=re.S)
    return re.sub(r'\s+',' ',part).strip()[:1050]

with SOURCE.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
assert len(rows)==116 and len(set(x['ID'] for x in rows))==116
with zipfile.ZipFile(AUDIT) as z:plans={d:z.read(ZIP_PATH.format(d=d)).decode() for d in ['V1','V2','V3','V4','V5']}
for item in rows:
    ident=item['ID'];domain=item['Domain']
    available,section=heading_chunk(plans[domain],ident)
    status,what,proof,why=FIXES.get(ident,(item['V384_Verdict'],'No V385 patch independently proved; retain previous verdict.','No isolated V385 RED/GREEN performed.',item['Title']))
    item.update({
        'V385_Verdict':status,
        'V385_Root_Cause_or_Prior_Allegation':why,
        'V385_Fix_Applied_or_Blocked':what,
        'V385_CPU_Proof_or_Gap':proof,
        'V382_Fix_Plan_Available':str(available),
        'V382_Fix_Plan_Source':ZIP_PATH.format(d=domain),
        'V382_Proposed_Method_Excerpt':brief_plan(section),
        'V385_Why_Unfixed_or_Retained':(
            '' if status=='FIX_REPRODUCED_CPU' else
            SPECIAL_UNFIXED.get(ident,(
                'Requires reproducible failure & independent CPU regression for this exact claim; '
                'the V382 fix is a proposal, not proof that it is correct for V385. '
                'Preserve frozen source/parity and avoid untested algorithm changes.'
                if item['Reachability'] not in ('LEGACY','OPTIONAL') else
                'Legacy/optional branch is not the active Neighbor82 world. '
                'Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN.'))),
    })
out=HERE/'116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv'
with out.open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
assert set(FIXES)<=set(x['ID'] for x in rows)
counts=collections.Counter(x['V385_Verdict'] for x in rows)
(HERE/'V385_AUDIT_COUNTS.json').write_text(json.dumps({'total':116,'statuses':dict(counts),'worktree_branch':'audit/v385-remaining-audit-fixes-20261210','baseline_commit':'56a1c547b4b8a95712bc6b9314d7ab70f43f529a','changed_issue_ids':list(FIXES)},indent=2))
open_ids=[x for x in rows if x['V385_Verdict'] in ('PARTIAL_OR_CONTESTED','NOT_INDEPENDENTLY_VERIFIED')]
lines=['# V385 — các nguyên nhân/biện pháp trong V382 chưa được đóng với bằng chứng CPU','',
       'Nguồn: `116_ISSUE_V384_INPUT.csv` + `V382_DEEP_AUDIT_ROOT_CAUSES_AND_FIXES_20261210.zip`. **Trích đoạn V382 là đề xuất, không phải kết quả thử V385**.',
       f'V385: {dict(counts)}; còn mở = {len(open_ids)}. Phân loại chính xác nằm trong CSV.',
       '','Không được ngầm coi người báo cáo đúng: tiêu đề là cáo buộc kiểm toán, chưa phải phản ví dụ tái hiện trên code mới.', '']
for row in open_ids:
    lines += [f'## {row["ID"]} — {row["Title"]}','',
        f'- **Trạng thái V385:** {row["V385_Verdict"]}; {row["Reachability"]}, mức {row["Severity"]}.',
        f'- **Vị trí mã nguồn báo cáo:** {row["File_Location"]}.',
        f'- **Nguyên nhân cáo buộc V382 / điều đã biết:** {row["V385_Root_Cause_or_Prior_Allegation"]}.',
        f'- **Phương án ghi trong ZIP V382 ({row["V382_Fix_Plan_Available"]}):** {row["V382_Proposed_Method_Excerpt"]}.',
        f'- **Đã áp dụng hay không:** {row["V385_Fix_Applied_or_Blocked"]}.',
        f'- **Bằng chứng hoặc phép thử còn thiếu:** {row["V385_CPU_Proof_or_Gap"]}.',
        f'- **Lý do chưa đóng:** {row["V385_Why_Unfixed_or_Retained"]}.', '']
(HERE/'OPEN_ISSUES_V385_ROOT_CAUSE_AND_FIX_PROPOSALS.md').write_text('\n'.join(lines))
print('VERDICTS',dict(counts),'OPEN',len(open_ids),'V382 plan hits',sum(x['V382_Fix_Plan_Available']=='True' for x in rows))
print('FILES',out.stat().st_size,(HERE/'OPEN_ISSUES_V385_ROOT_CAUSE_AND_FIX_PROPOSALS.md').stat().st_size)
