#!/usr/bin/env python3
"""V150 exhaustive inventory and evidence-addressed conflict audit (read-only)."""
from __future__ import annotations
import ast,csv,hashlib,json,re,sys,collections
from pathlib import Path
ROOT=Path(sys.argv[1]).resolve()
OUT=Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'reports').mkdir(exist_ok=True)
def read(path):
 p=ROOT/path
 return p.read_text(encoding='utf-8',errors='replace') if p.is_file() else ''
def first(path,needle):
 txt=read(path)
 for no,line in enumerate(txt.splitlines(),1):
  if needle in line:return {'file':path,'line':no,'excerpt':line.strip()[:260],'verified':True}
 return {'file':path,'needle':needle,'verified':False}
# Source-based evidence; findings with no experimental reproduction remain explicitly NON-CONFIRMED.
SPEC=r"""
C01~P0~CONFIRMED_STATIC~V149 mặc định chọn hybrid không phải XY-only canonical~Parser đặt hybrid là default nên gọi không có flag có thể đổi loại policy/action và network path.~Benchmark hai action bị lẫn vào hybrid.~Luôn pin --baseline-mode canonical_continuous và lưu flag trong run identity.~scripts/gpu/run_v149_audited_rollout.py~default="hybrid"
C02~P0~CONFIRMED_STATIC~V149 mặc định 900 vector steps không phải 20000 episode training~--steps là vòng lặp vector, số episode hoàn thành phụ thuộc termination, với horizon=900 thì 900 vector steps chỉ khoảng một episode mỗi env nếu không kết thúc sớm.~Người dùng tưởng 20000 episodes nhưng run khác hoàn toàn.~Dùng episode-target runner có early stops hoặc ghi train episodes thực tế; giữ frozen 900 horizon.~scripts/gpu/run_v149_audited_rollout.py~default=900)
C03~P1~CONFIRMED_STATIC~Final test 1000 episodes không bật mặc định~--eval-episodes default 0, path heldout chỉ chạy khi >0.~Không có kết quả test 1000 nếu chạy lệnh mặc định.~Pin --eval-episodes 1000, seed riêng, model selection policy rõ.~scripts/gpu/run_v149_audited_rollout.py~default=0)
C04~P1~CONFIRMED_STATIC~Validation định kỳ không bật mặc định~--eval-interval=0, model best không được chọn.~Có thể chỉ báo final model, không có best validation.~Pin --eval-interval hợp lý và --save-checkpoint khi thực hiện training thật.~scripts/gpu/run_v149_audited_rollout.py~parser.add_argument("--eval-interval"
C05~P1~CONFIRMED_STATIC~Checkpoint và resume bị tắt nếu thiếu flags~--checkpoint-interval default0 và --save-checkpoint None.~Mất phiên thuê GPU có thể mất khả năng resume.~Chọn model-only plus periodic full-state trên disk đủ lớn, snapshot khác nhau.~scripts/gpu/run_v149_audited_rollout.py~parser.add_argument("--save-checkpoint"
C06~P1~CONFIRMED_STATIC~W&B và Hugging Face bridge chưa được nối trực tiếp runner V149~Runner dùng JSONL forensic local, không gọi live metrics bridge/upload HF trực tiếp.~Không tự có đồ thị online hoặc ZIP trên HF dù mô-đun phụ có.~Thêm một wrapper MLOps tích hợp + online canary có kiểm checksum, không sửa core.~scripts/gpu/run_v149_audited_rollout.py~from v138_forensic_journal
C07~P0~CONFIRMED_STATIC~Warp gpu extra có nguy cơ lấy bản không phù hợp R550~Hai pyproject khai báo warp-lang==1.18.0 trong khi requirements dùng +cu12 wheel và driver550 cần CUDA12 compatibility.~pip install -e .[gpu] có thể chọn default binary không tương thích.~Cài yêu cầu đã pin requirements.txt hoặc sử dụng install_warp_compat.py; tránh generic extra trên R550.~pyproject.toml~gpu = ["warp-lang==1.18.0"]
C08~P1~CONFIRMED_STATIC~Hai package pyproject đều khai GPU extra warp không có +cu12~Research package cũng khai warp-lang==1.18.0 không có suffix.~Cài phần research riêng với gpu extra có thể tái gây không có GPU Warp.~Tạo constraint chung theo driver; không đổi binary đang dùng khi đã kiểm chứng.~research/zhang_xue/pyproject.toml~gpu = ["warp-lang==1.18.0"]
C09~P1~RESOURCE_RISK~CPU replay 500k FP32 cần gần 12.4GiB RAM~replay_preflight kiểm tra MemAvailable + reserve 4GiB nhưng chưa kiểm OOM đồng thời learner+data loaders+MLOps.~Máy Vast 31GiB không có swap dễ cạn RAM khi full checkpoint và training.~Theo dõi RSS/cgroup peak; giữ đúng 500k; giảm concurrency hoặc thuê RAM nhiều hơn.~scripts/gpu/v140_training_recipe.py~reserve=4*1024**3
C10~P0~RESOURCE_RISK~Full-state checkpoint có thể cần hơn 2 lần dung lượng replay trong lúc atomic save~save_full_state gom replay và Warp/RNG rồi dùng torch.save atomic; peak disk cho old+tmp+new tùy retention.~32GiB disk sau install chỉ còn hạn chế, với mỗi resume >=12GiB dễ ENOSPC.~Preflight disk free trước mỗi save, quay vòng tối đa 1 state và model, tốt hơn ghi sang persistent volume.~scripts/gpu/p02_run_state.py~_atomic_torch_save(state,path)
C11~P1~RESOURCE_RISK~torch.compile bật mặc định trên GPU 12GiB~compile mạng actor/critic có thể JIT nhiều graphs và tăng peak VRAM.~Có thể OOM/stall khi full batch=2048.~Smoke --no-compile-networks trước, A/B compile and no-compile sau.~scripts/gpu/run_v149_audited_rollout.py~parser.add_argument("--compile-networks"
C12~P1~CONFIRMED_STATIC~MATD3 uniform warmup mặc định bằng 0~Trước learning starts, runner gọi learner.act_batch thay vì uniform samples nếu flag0.~Khởi tạo replay hẹp dễ dẫn tanh saturation collapse theo log cũ.~Ablation --uniform-warmup và đối chiếu chính sách canonical.~scripts/gpu/run_v149_audited_rollout.py~default=0, dest="uniform_warmup_transitions"
C13~P1~CONFIRMED_BEHAVIOR_PRIOR~MATD3 canonical actor update trên UAV inactive~Actor loss canonical không mask obs alive ở learner actor step; previous CPU all-dead gradient nonzero.~Actor học các action không được thực thi.~Giữ canonical làm control; dùng V147 masked variant opt-in và test nhiều seed.~uav_network/algorithms/baselines/canonical_continuous.py~def update
C14~P1~CONFIRMED_BEHAVIOR_PRIOR~MASAC canonical alpha và actor update UAV inactive~Original actor/alpha không loại transition dead, trong khi act_batch zero action dead.~Không khớp alive semantics, alpha drift vô nghĩa.~Dùng --v149-per-agent-alpha opt-in, không ghi đè vanilla và tránh trộn checkpoint.~uav_network/algorithms/baselines/v149_masked_continuous.py~self.alpha_opt.step(alive_mask=active_mask)
C15~P1~CONFIRMED_STATIC~Checkpoint V149 MASAC masked không tương thích định dạng shared Adam cũ~Loader V149 bắt format per-coordinate mới.~Resume checkpoint canonical/V147 không thể trực tiếp chuyển sang alpha optimizer mới.~Khởi tạo training V149 riêng hoặc migration được kiểm chứng; không bỏ validation format.~uav_network/algorithms/baselines/v149_masked_continuous.py~v149_masked_per_coordinate_adam_masac
C16~P1~UNVERIFIED_NUMERICAL~DS numeric float64 reference chưa tích hợp kernels Warp active~Code DS reference xử lý conflict cao, nhưng active Warp vẫn là bản frozen độc lập.~Không thể tuyên bố high-conflict bug đã sửa thực tế CUDA.~Thực hiện CUDA parity reference và nhân quả trước khi thay kernel.~research/zhang_xue/src/zhang_xue/gpu/v149_ds_reference.py~def ds_counts_stable
C17~P1~CONFIRMED_STATIC~PEER dissemination và data mule forwarding bị tắt~Scenario frozen đặt false.~Không thể tuyên bố policy học relay hoặc peer routing; kênh PEER khác thiết kế network RL.~Chỉ diễn giải là baseline XY navigation + local communication; branch riêng cho learned networking.~research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml~enable_peer_dissemination: false
C18~P1~CONFIRMED_STATIC~TX power fixed và disabled power control~Scenario đặt tx_power_w0.1 và control false.~Không có action chọn công suất truyền.~Không báo TX control như đóng góp RL; ablation mới phải có physics và budget riêng.~research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml~enable_tx_power_control: false
C19~P1~METHOD_LIMITATION~MAC surrogate Warp chưa được chứng minh bit parity với full SimPy UavNetSim~Network kernel vector hóa và nguồn UavNetSim event-based khác cấu trúc simulation.~Không được claim parity packet-by-packet khi chỉ có synthetic numeric cases.~Bổ sung trace cùng seed/slot/queue và thống kê PDR delay with confidence intervals.~scripts/gpu/v98_simpy_vs_warp_mac_parity.py~simpy
C20~P1~MEASUREMENT_RISK~Coverage metrics chưa chắc là diện tích geometric độc lập~Ledger-derived coverage có thể đo đã xử lý belief thay vì footprint quan sát thực.~Bài báo dễ suy luận nhầm coverage vật lý.~Bổ sung independent geometry truth map, false pos controls và AUC.~scripts/gpu/episode_metrics_v87.py~coverage
C21~P1~SCIENTIFIC_SEMANTICS~Raw action shield khác executed action~Replay default raw nhưng safety shield thay đổi action tại world.step.~Đây là shielded MDP có thể hợp lệ nhưng khác thuật toán trên action vật lý trực tiếp.~Ghi rõ formulation, tách raw/executed counters, không relabel thiếu chứng cứ.~scripts/gpu/run_v149_audited_rollout.py~default="raw")
C22~P1~SCIENTIFIC_SEMANTICS~Truncated horizon và terminated cần chuẩn Bellman rõ~Replay code chuyển terminated, không nhét truncated vào TD mask.~Có thể đúng TimeLimit continuing task, sai nếu horizon terminal finite-horizon MDP nội tại.~Quyết định semantics bài báo, test Bellman at step900.~scripts/gpu/run_v149_audited_rollout.py~nextstate, term,
C23~P1~METHODOLOGY_RISK~Heldout final dùng learner last, chưa reload best validation~Mã cuối runner eval learner đang giữ sau last update dù best checkpoint có thể ở bước trước.~Đánh giá policy cuối và best policy là hai câu hỏi khác nhau.~Nếu paper chọn best model, reload best.pt rồi test disjoint, log identity SHA.~scripts/gpu/run_v149_audited_rollout.py~result["heldout_evaluation"] = evaluate_policy_heldout(
C24~P1~METHODOLOGY_RISK~MATD3 policy_delay tạo số actor updates khác MASAC~MATD3 actor chỉ update mỗi 2 critic steps, MASAC actor mỗi update.~So sánh updates_per_step giống nhau không có actor SGD steps giống nhau.~Báo actor/critic updates và walltime, quy định fairness trước experiment.~uav_network/algorithms/baselines/canonical_continuous.py~policy_delay
C25~P2~PERFORMANCE_RISK~CPU replay D2H H2D và pinned allocation mỗi sample~Replay lấy mẫu CPU rồi pin_memory và to(device) mỗi minibatch.~Có thể CPU↔GPU băng thông là nút cổ chai.~Profile sample_ms transfer_ms optimizer_ms GPU utilization.~scripts/gpu/v141_cpu_only_replay.py~pin_memory()
C26~P1~POLICY_FAILURE~Năm launcher vượt chính sách 500 dòng~Git project policy check hard-fails khi 5 scripts GPU hơn 500 lines.~CI full policy gate bị block dù source syntax đúng.~Refactor shared helpers có test tương đương và giữ core frozen; không nới policy vô cớ.~scripts/gpu/run_v149_audited_rollout.py~def main
C27~P1~REGRESSION_FAILURE~Test cũ hardcode 30 algorithm Python files, hiện có 34~V147 V149 thêm 4 optional modules nhưng test V122/V123/V127/V132 vẫn count toàn tree.~4 tests FAIL dù frozen subset SHA có thể nguyên vẹn.~Assert 30 frozen manifest paths byte-identical, tách extension modules khỏi exact count.~tests/test_v123_gimbal_action_contracts.py~len(algos)==30
C28~P1~PACKAGING_FAILURE~Thiếu output V127 pilot theo path tests~Snapshot không mang outputs/v127_audit_and_action_pilot bị .gitignore bỏ.~Hai V128 evidence tests FileNotFoundError, không thể reproduce từ ZIP.~Đóng gói read-only fixture provenance hoặc skip có lý do riêng cho artifact-only assertions.~tests/test_v128_scenario_evidence_contracts.py~V127_ACTION_PILOT_CRN_RESULTS.json
C29~P1~PACKAGING_FAILURE~Thiếu V136 frozen lineage report ở parent reports~Test V137 mở ROOT.parent/reports/V136_FROZEN_SOURCE_LINEAGE_SHA256.json không có.~Bộ test 33 frozen paths lỗi FileNotFoundError trước khi kiểm checksum.~Kèm report đúng SHA trong archive hoặc đưa test fixture độc lập.~tests/test_v137_benchmarl_curve_protocol.py~V136_FROZEN_SOURCE_LINEAGE_SHA256.json
C30~P1~CONFIRMED_STATIC~V149 runner result metadata còn version V87~version value là world lineage chứ không phải training release V149.~Người đọc logs có thể gán nhầm kết quả cho V87.~Ghi scenario_version, runner_version, code_hash riêng.~scripts/gpu/run_v149_audited_rollout.py~"version": "V87"
C31~P1~CONFIRMED_STATIC~Mặc định validation/test cadence khác kỳ vọng 100 episodes/100 steps~Validation 4 episodes khi eval-interval bật, không tự là 100/100 hay 1000 final.~Không trùng protocol benchmark đã thảo luận.~Pin --validation-episodes 100 --eval-interval 100 --eval-episodes 1000 theo budget thực.~scripts/gpu/run_v149_audited_rollout.py~default=4)
C32~P2~METHODOLOGY_RISK~Default E1024 900 vector step + UTD1 chỉ khoảng 770 learner updates~Warmup threshold 131072 transitions khoảng 128 vector steps; tối đa gần 773 updates sau warmup.~Không thể mong hội tụ 20k episodes hoặc 100k updates theo default.~Tăng training budget được đánh dấu rõ sau canary, đo actual updates.~scripts/gpu/run_v149_audited_rollout.py~default=131072)
C33~P2~SCIENTIFIC_LIMITATION~Bản đồ 1km XY và altitude cố định không phải full 3D trajectory RL~Action hai velocity XY, sensor 3D occlusion; Z không được policy điều khiển.~Không suy diễn learned altitude/path 3D motion từ experiment.~Ghi rõ fixed altitude 50m và 2D control with 3D sensing effects.~research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml~enable_3d_sensing_occlusion: true
C34~P2~NUMERICAL_RISK~DS mass normalization high-conflict underflow chưa chứng minh giải quyết trên GPU~V149 float64 reference không thay mass kernel raw_u16; path vacuous tại gần zero có thể làm mất conflict.~False-negative/uncertainty bias khi high conflict.~Test FP32/FP64 adversarial counts, Warp parity, no hidden truth.~research/zhang_xue/src/zhang_xue/gpu/v149_ds_reference.py~den=mf_num+me_num+mu_num
C35~P2~NUMERICAL_RISK~False-positive evidence unlatch cần thống kê thực~enable_fp_unlatch true nhưng không có kết quả FPR/FNR robust seeds ở mã.~Không được gọi always latched, cũng không được claim đã loại false alarm.~Tách threshold/latch logs và Ablation multiple seeds.~research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml~enable_fp_unlatch: true
C36~P2~HARDWARE_LIMIT~Vast mới RAM31GiB 12GB VRAM driver550 CUDA12.4~Cùng 1024 env và 2048 batch vẫn có thể vướng GPU VRAM/CPU peak dù CUDA initialization pass.~Cần GPU full learner end-to-end, profiling và reserve disk.~Ghi actual GPU memory, CPU RSS, throughput và abort on failure.~scripts/gpu/run_v149_audited_rollout.py~default=1024)
C37~P2~SAFETY_LIMIT~Warp safety shield 66 candidate có thể can thiệp cao~Safety may zero/modify proposed action and gradient objective remains on raw action.~Policy có thể collapse/saturate dù collision rate0.~Report safety intervention shield_cost, before/after action, independent safety tests.~research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml~uav_safe_distance_m: 50.0
C38~P1~REPRODUCIBILITY_LIMIT~Resume exact parity chưa được chứng minh cho joint Warp+Torch toàn E1024~P02 saves RNG/world/replay yet cross-run bitwise parity may fail due GPU async kernels or different hardware and version.~Checkpoint loaded không đảm bảo identical sequence nếu ABI/driver khác.~Test interrupted vs uninterrupted 3-way checksum and world actions on new Vast.~scripts/gpu/p02_run_state.py~restore_warp(world,bundle
C39~P2~METHODOLOGY_RISK~Seed validation and heldout disjoint by seed but not necessarily coverage independent~Pairwise distinct initial seeds validated; time-based world traces and chosen checkpoint also cần train split leakage audit.~Overfitting by repeated validation and misleading heldout.~Log seed schedules per episode and never peek final for selection.~scripts/gpu/run_v149_audited_rollout.py~args.validation_seed == args.eval_seed
C40~P1~CONFIRMED_RUNTIME~Vast đã cài W&B HF nhưng thiếu token để upload online~Đã cài wandb và huggingface_hub trong Venv mới, cả WANDB_API_KEY và HF_TOKEN hiện không được thiết lập.~Online tracking/upload chưa thể thử thật, chưa có run ID.~Cấp token qua secret env ngoài source, chạy canary trước khi chạy production.~requirements.txt~pytest==9.2.0
C41~P2~SCIENTIFIC_LIMITATION~Physically different RF noise values across baseline vs stress~Baseline V103 has 4.3895e-13 W; stress profiles can use khoảng 4e-11 W.~Cross-scenario PDR/delivery comparisons cannot be attributed solely to policy.~Freeze baseline and profile table with exact noise and seed.~research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml~mac_noise_power_w: 4.38957709293155e-13
C42~P2~REPRODUCIBILITY_LIMIT~Runtime scenario overrides permit silently altering frozen scenario without editing YAML~--scenario-set passes into from_yaml, while SHA is raw file hash.~If report only file SHA, overrides produce different environment with identical source SHA.~Persist sorted scenario_set, resolved params and command line, validate frozen profile.~scripts/gpu/run_v149_audited_rollout.py~scenario_overrides=tuple(args.scenario_set)
C43~P1~OPERATIONAL_LIMIT~Vast GPU experiments require explicit experimental physics acknowledgement~Runner fails closed without --allow-experimental-physics.~Copy-paste training command from legacy docs may block at startup.~Use acknowledged flag only after reviewing V83 scope, do not remove gate.~scripts/gpu/run_v149_audited_rollout.py~if not args.allow_experimental_physics:
C44~P2~QUALITY_LIMIT~Skipped 33 tests leave CUDA and optional gates uncovered in full CPU run~Skip means feature/test path not exercised, not pass.~Do not claim all modules validated by 795 passed counts.~Run GPU-specific and cloud integration tests separately with markers and evidence logs.~tests/test_v149_ds_reference.py~def test
C45~P2~OPERATIONAL_LIMIT~Versioned duplicate runners can launch different experiments from same source tree~V140 V141 V145 V147 V149 entrypoints coexist, defaults differ.~Easy to use wrong runner/hyperparameters inadvertently.~Expose one explicit documented entrypoint and fingerprint per run; no deletion of historical code.~scripts/gpu/run_v145_core_r500k_rollout.py~def main
C46~P2~SCIENTIFIC_LIMITATION~Learned relay/route selection is not part of XY-only canonical~Canonical comm destination generated by deterministic rule/mask rather than actor trainable action.~Do not claim RL route performance gains as physics effect.~Keep comm heuristic as baseline, create separate experiment branch for additional actions.~uav_network/algorithms/baselines/canonical_continuous.py~event_driven
C47~P2~QUALITY_LIMIT~Stale comments still reference seven-radio and earlier V84/V87~Package metadata and CLI docstring predate active 6-UAV 2-action V103 scenario.~Incorrect documentation can lead wrong reproduction decisions.~Clarify lineage, prefer actual frozen YAML and runtime provenance, do not mutate study identity.~pyproject.toml~seven-radio
C48~P1~GPU_SMOKE_PASS~MATD3 MASAC E1024 B2048 đã chạy 7 updates trên Vast mới~E1024 B2048 8 vector steps learning_starts2048, cả canonical MATD3 và V149 masked MASAC run hoàn tất CUDA.~Chỉ chứng minh smoke hữu hạn, KHÔNG chứng minh học hội tụ hay full horizon900.~Giữ log JSON nguồn, huấn luyện thực sau khi giải quyết policy/eval/resource/cloud.~scripts/gpu/run_v149_audited_rollout.py~learner.update(
"""
lines=[l for l in SPEC.strip().splitlines() if l.strip()]
findings=[]
for l in lines:
 parts=l.split('~')
 if len(parts)!=9: raise ValueError((len(parts),l))
 id_,priority,status,title,cause,impact,remediation,path,needle=parts
 ev=first(path,needle)
 findings.append(dict(id=id_,priority=priority,status=status,title=title,root_cause=cause,impact=impact,remediation=remediation,evidence=[ev]))
# Inventory every file and compile-check all Python syntax without pycache writes.
records=[];syntax_errors=[];modules=collections.Counter();abs_imports=collections.Counter()
for p in sorted(ROOT.rglob('*')):
 if not p.is_file():continue
 rel=str(p.relative_to(ROOT))
 if any(d in p.parts for d in ('__pycache__','.pytest_cache','.git','.venv')):continue
 data=p.read_bytes()
 record={'path':rel,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'lines':len(data.splitlines()) if p.suffix in ('.py','.md','.yaml','.yml','.toml','.txt','.sh') else ''}
 records.append(record)
 if p.suffix=='.py':
  try:
   tree=ast.parse(data.decode('utf-8-sig'),filename=rel)
  except (SyntaxError,UnicodeDecodeError) as e:
   syntax_errors.append({'path':rel,'error':str(e)});continue
  for node in ast.walk(tree):
   if isinstance(node,ast.Import):
    for a in node.names:abs_imports[a.name.split('.')[0]]+=1
   elif isinstance(node,ast.ImportFrom) and node.module:
    abs_imports[node.module.split('.')[0]]+=1
  modules[rel.split('/')[0]]+=1
with (OUT/'reports/ALL_SOURCE_INVENTORY.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['path','bytes','sha256','lines']);w.writeheader();w.writerows(records)
(OUT/'reports/IMPORT_FREQUENCY.json').write_text(json.dumps(abs_imports,indent=2,ensure_ascii=False))
yaml_errors=[]
try:
 import yaml
 for p in ROOT.rglob('*.yaml'):
  if any(x in p.parts for x in ('.venv','__pycache__')):continue
  try: yaml.safe_load(p.read_text())
  except Exception as e:yaml_errors.append({'path':str(p.relative_to(ROOT)),'error':str(e)})
except ImportError:yaml_errors.append({'error':'PyYAML not available for YAML pass'})
# CPU pytest report may be run in a separate environment; preserve raw result and parse failures.
log=OUT/'logs/full_cpu_pytest.log'
test_failures=[];test_summary=''
if log.exists():
 t=log.read_text(errors='replace')
 test_failures=[i[7:] for i in t.splitlines() if i.startswith('FAILED ')]
 for ln in reversed(t.splitlines()):
  if re.search(r'\d+ failed.*\d+ passed',ln):test_summary=ln.strip();break
# frozen fingerprints
frozen={
 'canonical_algorithms':{'path':'uav_network/algorithms/baselines/canonical_continuous.py','expected':'b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'},
 'v103_scenario':{'path':'research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml','expected':'3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5'}
}
for v in frozen.values():
 v['actual']=hashlib.sha256((ROOT/v['path']).read_bytes()).hexdigest()
 v['pass']=v['actual']==v['expected']
summary={'source_path':str(ROOT),'source_files':len(records),'python_files':sum(r['path'].endswith('.py') for r in records),'source_bytes':sum(r['bytes'] for r in records),'syntax_errors':syntax_errors,'yaml_errors':yaml_errors,'findings_count':len(findings),'findings_per_status':dict(collections.Counter(x['status'] for x in findings)),'findings_per_priority':dict(collections.Counter(x['priority'] for x in findings)),'source_evidence_missing':[x['id'] for x in findings if not all(y['verified'] for y in x['evidence'])],'test_summary':test_summary,'failed_test_names':test_failures,'frozen_integrity':frozen,'coverage_note':'Static inventory, AST, YAML, CPU regression and bounded GPU runtime checks; not mathematical proof that no other conflict exists.'}
(OUT/'reports/RESULTS_SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
(OUT/'reports/FINDINGS_48.json').write_text(json.dumps(findings,indent=2,ensure_ascii=False))
md=['# V150 FULL SOURCE CONFLICT AUDIT — V149 frozen / NEW VAST (29-11-2026)','',
 '## Phạm vi, phương pháp và giới hạn',
 'Đã quét toàn bộ các file source trong snapshot; AST Python, YAML, SHA256; CPU pytest và GPU smoke ghi log riêng. Phân biệt bug tái hiện, incompatibility tĩnh, methodology mismatch và các risk CHƯA CHỨNG MINH.',
 'Bộ đếm:',f"- Source files: {len(records)}; Python files: {summary['python_files']}; syntax errors: {len(syntax_errors)}; YAML parser errors: {len(yaml_errors)}.",
 f"- Findings catalog: {len(findings)} (không phải đều là bugs); CPU full suite: {test_summary or 'pending'}.",
 f"- Frozen: canonical {frozen['canonical_algorithms']['pass']}; V103 {frozen['v103_scenario']['pass']}.",
 'Quan trọng: 10 test failures do 4 test len(algos)==30 trong khi extension34, 2 V127 output missing, 1 V136 lineage missing, 3 policy tests vì 5 files >500 dòng; không được đồng nhất với GPU CUDA fail.',
 '',
 '## 48 vấn đề / conflict / risk — mỗi mục có nguyên nhân, hậu quả, line evidence',
 '']
for it in findings:
 md.append('### '+it['id']+' ['+it['priority']+' / '+it['status']+'] '+it['title'])
 md.append('**Nguyên nhân:** '+it['root_cause'])
 md.append('**Hậu quả:** '+it['impact'])
 md.append('**Khắc phục/kiểm định:** '+it['remediation'])
 for e in it['evidence']:
  if e['verified']:md.append('**Source:** '+e['file']+':'+str(e['line'])+' — '+e['excerpt'])
  else:md.append('**Chưa định vị đủ bằng chứng:** '+e['file']+' needle '+e['needle'])
 md.append('')
md.extend(['## Kiểm thử và độ bao phủ','', 'Lỗi Python syntax: '+str(syntax_errors[:15]),'Lỗi YAML parser: '+str(yaml_errors[:15]), 'Source-location not matched: '+str(summary['source_evidence_missing']), '', 'Xem logs, all source inventory, immutable SHA manifest, và original V149 release report. STATUS=UNVERIFIED không được diễn giải thành đã fix.', ''])
(OUT/'reports/FULL_48_FINDINGS_VI.md').write_text('\n'.join(md),encoding='utf-8')
print('AUDIT_SUMMARY',json.dumps({k:summary[k] for k in ('source_files','python_files','findings_count','source_evidence_missing','test_summary')},ensure_ascii=False))
