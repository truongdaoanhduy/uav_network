# V150 FULL SOURCE CONFLICT AUDIT — V149 frozen / NEW VAST (29-11-2026)

## Phạm vi, phương pháp và giới hạn
Đã quét toàn bộ các file source trong snapshot; AST Python, YAML, SHA256; CPU pytest và GPU smoke ghi log riêng. Phân biệt bug tái hiện, incompatibility tĩnh, methodology mismatch và các risk CHƯA CHỨNG MINH.
Bộ đếm:
- Source files: 527; Python files: 377; syntax errors: 0; YAML parser errors: 0.
- Findings catalog: 48 (không phải đều là bugs); CPU full suite: 10 failed, 795 passed, 33 skipped, 201 subtests passed in 82.86s (0:01:22).
- Frozen: canonical True; V103 True.
Quan trọng: 10 test failures do 4 test len(algos)==30 trong khi extension34, 2 V127 output missing, 1 V136 lineage missing, 3 policy tests vì 5 files >500 dòng; không được đồng nhất với GPU CUDA fail.

## 48 vấn đề / conflict / risk — mỗi mục có nguyên nhân, hậu quả, line evidence

### C01 [P0 / CONFIRMED_STATIC] V149 mặc định chọn hybrid không phải XY-only canonical
**Nguyên nhân:** Parser đặt hybrid là default nên gọi không có flag có thể đổi loại policy/action và network path.
**Hậu quả:** Benchmark hai action bị lẫn vào hybrid.
**Khắc phục/kiểm định:** Luôn pin --baseline-mode canonical_continuous và lưu flag trong run identity.
**Source:** scripts/gpu/run_v149_audited_rollout.py:59 — parser.add_argument("--baseline-mode", choices=["hybrid", "canonical_continuous"], default="hybrid")

### C02 [P0 / CONFIRMED_STATIC] V149 mặc định 900 vector steps không phải 20000 episode training
**Nguyên nhân:** --steps là vòng lặp vector, số episode hoàn thành phụ thuộc termination, với horizon=900 thì 900 vector steps chỉ khoảng một episode mỗi env nếu không kết thúc sớm.
**Hậu quả:** Người dùng tưởng 20000 episodes nhưng run khác hoàn toàn.
**Khắc phục/kiểm định:** Dùng episode-target runner có early stops hoặc ghi train episodes thực tế; giữ frozen 900 horizon.
**Source:** scripts/gpu/run_v149_audited_rollout.py:43 — parser.add_argument("--steps", type=int, default=900)

### C03 [P1 / CONFIRMED_STATIC] Final test 1000 episodes không bật mặc định
**Nguyên nhân:** --eval-episodes default 0, path heldout chỉ chạy khi >0.
**Hậu quả:** Không có kết quả test 1000 nếu chạy lệnh mặc định.
**Khắc phục/kiểm định:** Pin --eval-episodes 1000, seed riêng, model selection policy rõ.
**Source:** scripts/gpu/run_v149_audited_rollout.py:82 — parser.add_argument("--eval-episodes", type=int, default=0)

### C04 [P1 / CONFIRMED_STATIC] Validation định kỳ không bật mặc định
**Nguyên nhân:** --eval-interval=0, model best không được chọn.
**Hậu quả:** Có thể chỉ báo final model, không có best validation.
**Khắc phục/kiểm định:** Pin --eval-interval hợp lý và --save-checkpoint khi thực hiện training thật.
**Source:** scripts/gpu/run_v149_audited_rollout.py:69 — parser.add_argument("--eval-interval", type=int, default=0,

### C05 [P1 / CONFIRMED_STATIC] Checkpoint và resume bị tắt nếu thiếu flags
**Nguyên nhân:** --checkpoint-interval default0 và --save-checkpoint None.
**Hậu quả:** Mất phiên thuê GPU có thể mất khả năng resume.
**Khắc phục/kiểm định:** Chọn model-only plus periodic full-state trên disk đủ lớn, snapshot khác nhau.
**Source:** scripts/gpu/run_v149_audited_rollout.py:63 — parser.add_argument("--save-checkpoint", type=Path, default=None)

### C06 [P1 / CONFIRMED_STATIC] W&B và Hugging Face bridge chưa được nối trực tiếp runner V149
**Nguyên nhân:** Runner dùng JSONL forensic local, không gọi live metrics bridge/upload HF trực tiếp.
**Hậu quả:** Không tự có đồ thị online hoặc ZIP trên HF dù mô-đun phụ có.
**Khắc phục/kiểm định:** Thêm một wrapper MLOps tích hợp + online canary có kiểm checksum, không sửa core.
**Source:** scripts/gpu/run_v149_audited_rollout.py:186 — from v138_forensic_journal import StepRewardJournal

### C07 [P0 / CONFIRMED_STATIC] Warp gpu extra có nguy cơ lấy bản không phù hợp R550
**Nguyên nhân:** Hai pyproject khai báo warp-lang==1.18.0 trong khi requirements dùng +cu12 wheel và driver550 cần CUDA12 compatibility.
**Hậu quả:** pip install -e .[gpu] có thể chọn default binary không tương thích.
**Khắc phục/kiểm định:** Cài yêu cầu đã pin requirements.txt hoặc sử dụng install_warp_compat.py; tránh generic extra trên R550.
**Source:** pyproject.toml:14 — gpu = ["warp-lang==1.18.0"]

### C08 [P1 / CONFIRMED_STATIC] Hai package pyproject đều khai GPU extra warp không có +cu12
**Nguyên nhân:** Research package cũng khai warp-lang==1.18.0 không có suffix.
**Hậu quả:** Cài phần research riêng với gpu extra có thể tái gây không có GPU Warp.
**Khắc phục/kiểm định:** Tạo constraint chung theo driver; không đổi binary đang dùng khi đã kiểm chứng.
**Source:** research/zhang_xue/pyproject.toml:13 — gpu = ["warp-lang==1.18.0"]

### C09 [P1 / RESOURCE_RISK] CPU replay 500k FP32 cần gần 12.4GiB RAM
**Nguyên nhân:** replay_preflight kiểm tra MemAvailable + reserve 4GiB nhưng chưa kiểm OOM đồng thời learner+data loaders+MLOps.
**Hậu quả:** Máy Vast 31GiB không có swap dễ cạn RAM khi full checkpoint và training.
**Khắc phục/kiểm định:** Theo dõi RSS/cgroup peak; giữ đúng 500k; giảm concurrency hoặc thuê RAM nhiều hơn.
**Source:** scripts/gpu/v140_training_recipe.py:59 — free=available_host(); reserve=4*1024**3

### C10 [P0 / RESOURCE_RISK] Full-state checkpoint có thể cần hơn 2 lần dung lượng replay trong lúc atomic save
**Nguyên nhân:** save_full_state gom replay và Warp/RNG rồi dùng torch.save atomic; peak disk cho old+tmp+new tùy retention.
**Hậu quả:** 32GiB disk sau install chỉ còn hạn chế, với mỗi resume >=12GiB dễ ENOSPC.
**Khắc phục/kiểm định:** Preflight disk free trước mỗi save, quay vòng tối đa 1 state và model, tốt hơn ghi sang persistent volume.
**Source:** scripts/gpu/p02_run_state.py:220 — _atomic_torch_save(state,path)

### C11 [P1 / RESOURCE_RISK] torch.compile bật mặc định trên GPU 12GiB
**Nguyên nhân:** compile mạng actor/critic có thể JIT nhiều graphs và tăng peak VRAM.
**Hậu quả:** Có thể OOM/stall khi full batch=2048.
**Khắc phục/kiểm định:** Smoke --no-compile-networks trước, A/B compile and no-compile sau.
**Source:** scripts/gpu/run_v149_audited_rollout.py:53 — parser.add_argument("--compile-networks", action=argparse.BooleanOptionalAction, default=True)

### C12 [P1 / CONFIRMED_STATIC] MATD3 uniform warmup mặc định bằng 0
**Nguyên nhân:** Trước learning starts, runner gọi learner.act_batch thay vì uniform samples nếu flag0.
**Hậu quả:** Khởi tạo replay hẹp dễ dẫn tanh saturation collapse theo log cũ.
**Khắc phục/kiểm định:** Ablation --uniform-warmup và đối chiếu chính sách canonical.
**Source:** scripts/gpu/run_v149_audited_rollout.py:80 — type=int, default=0, dest="uniform_warmup_transitions",

### C13 [P1 / CONFIRMED_BEHAVIOR_PRIOR] MATD3 canonical actor update trên UAV inactive
**Nguyên nhân:** Actor loss canonical không mask obs alive ở learner actor step; previous CPU all-dead gradient nonzero.
**Hậu quả:** Actor học các action không được thực thi.
**Khắc phục/kiểm định:** Giữ canonical làm control; dùng V147 masked variant opt-in và test nhiều seed.
**Source:** uav_network/algorithms/baselines/canonical_continuous.py:193 — def update(self, batch):

### C14 [P1 / CONFIRMED_BEHAVIOR_PRIOR] MASAC canonical alpha và actor update UAV inactive
**Nguyên nhân:** Original actor/alpha không loại transition dead, trong khi act_batch zero action dead.
**Hậu quả:** Không khớp alive semantics, alpha drift vô nghĩa.
**Khắc phục/kiểm định:** Dùng --v149-per-agent-alpha opt-in, không ghi đè vanilla và tránh trộn checkpoint.
**Source:** uav_network/algorithms/baselines/v149_masked_continuous.py:460 — self.alpha_opt.step(alive_mask=active_mask)

### C15 [P1 / CONFIRMED_STATIC] Checkpoint V149 MASAC masked không tương thích định dạng shared Adam cũ
**Nguyên nhân:** Loader V149 bắt format per-coordinate mới.
**Hậu quả:** Resume checkpoint canonical/V147 không thể trực tiếp chuyển sang alpha optimizer mới.
**Khắc phục/kiểm định:** Khởi tạo training V149 riêng hoặc migration được kiểm chứng; không bỏ validation format.
**Source:** uav_network/algorithms/baselines/v149_masked_continuous.py:319 — "format": "v149_masked_per_coordinate_adam_masac",

### C16 [P1 / UNVERIFIED_NUMERICAL] DS numeric float64 reference chưa tích hợp kernels Warp active
**Nguyên nhân:** Code DS reference xử lý conflict cao, nhưng active Warp vẫn là bản frozen độc lập.
**Hậu quả:** Không thể tuyên bố high-conflict bug đã sửa thực tế CUDA.
**Khắc phục/kiểm định:** Thực hiện CUDA parity reference và nhân quả trước khi thay kernel.
**Source:** research/zhang_xue/src/zhang_xue/gpu/v149_ds_reference.py:20 — def ds_counts_stable(pos_count,neg_count,*,cfg=StableDSOptions()):

### C17 [P1 / CONFIRMED_STATIC] PEER dissemination và data mule forwarding bị tắt
**Nguyên nhân:** Scenario frozen đặt false.
**Hậu quả:** Không thể tuyên bố policy học relay hoặc peer routing; kênh PEER khác thiết kế network RL.
**Khắc phục/kiểm định:** Chỉ diễn giải là baseline XY navigation + local communication; branch riêng cho learned networking.
**Source:** research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml:11 — enable_peer_dissemination: false

### C18 [P1 / CONFIRMED_STATIC] TX power fixed và disabled power control
**Nguyên nhân:** Scenario đặt tx_power_w0.1 và control false.
**Hậu quả:** Không có action chọn công suất truyền.
**Khắc phục/kiểm định:** Không báo TX control như đóng góp RL; ablation mới phải có physics và budget riêng.
**Source:** research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml:37 — enable_tx_power_control: false

### C19 [P1 / METHOD_LIMITATION] MAC surrogate Warp chưa được chứng minh bit parity với full SimPy UavNetSim
**Nguyên nhân:** Network kernel vector hóa và nguồn UavNetSim event-based khác cấu trúc simulation.
**Hậu quả:** Không được claim parity packet-by-packet khi chỉ có synthetic numeric cases.
**Khắc phục/kiểm định:** Bổ sung trace cùng seed/slot/queue và thống kê PDR delay with confidence intervals.
**Source:** scripts/gpu/v98_simpy_vs_warp_mac_parity.py:402 — "upstream_packet_level_simpy_parity": "NOT_TESTED",

### C20 [P1 / MEASUREMENT_RISK] Coverage metrics chưa chắc là diện tích geometric độc lập
**Nguyên nhân:** Ledger-derived coverage có thể đo đã xử lý belief thay vì footprint quan sát thực.
**Hậu quả:** Bài báo dễ suy luận nhầm coverage vật lý.
**Khắc phục/kiểm định:** Bổ sung independent geometry truth map, false pos controls và AUC.
**Source:** scripts/gpu/episode_metrics_v87.py:56 — "team_coverage_pct": [],

### C21 [P1 / SCIENTIFIC_SEMANTICS] Raw action shield khác executed action
**Nguyên nhân:** Replay default raw nhưng safety shield thay đổi action tại world.step.
**Hậu quả:** Đây là shielded MDP có thể hợp lệ nhưng khác thuật toán trên action vật lý trực tiếp.
**Khắc phục/kiểm định:** Ghi rõ formulation, tách raw/executed counters, không relabel thiếu chứng cứ.
**Source:** scripts/gpu/run_v149_audited_rollout.py:58 — parser.add_argument("--replay-action-mode", choices=["raw", "raw_penalized", "executed", "dual"], default="raw")

### C22 [P1 / SCIENTIFIC_SEMANTICS] Truncated horizon và terminated cần chuẩn Bellman rõ
**Nguyên nhân:** Replay code chuyển terminated, không nhét truncated vào TD mask.
**Hậu quả:** Có thể đúng TimeLimit continuing task, sai nếu horizon terminal finite-horizon MDP nội tại.
**Khắc phục/kiểm định:** Quyết định semantics bài báo, test Bellman at step900.
**Source:** scripts/gpu/run_v149_audited_rollout.py:30 — def _store_transitions(replay, old, state, action, rew, nextobs, nextstate, term,

### C23 [P1 / METHODOLOGY_RISK] Heldout final dùng learner last, chưa reload best validation
**Nguyên nhân:** Mã cuối runner eval learner đang giữ sau last update dù best checkpoint có thể ở bước trước.
**Hậu quả:** Đánh giá policy cuối và best policy là hai câu hỏi khác nhau.
**Khắc phục/kiểm định:** Nếu paper chọn best model, reload best.pt rồi test disjoint, log identity SHA.
**Source:** scripts/gpu/run_v149_audited_rollout.py:530 — result["heldout_evaluation"] = evaluate_policy_heldout(

### C24 [P1 / METHODOLOGY_RISK] MATD3 policy_delay tạo số actor updates khác MASAC
**Nguyên nhân:** MATD3 actor chỉ update mỗi 2 critic steps, MASAC actor mỗi update.
**Hậu quả:** So sánh updates_per_step giống nhau không có actor SGD steps giống nhau.
**Khắc phục/kiểm định:** Báo actor/critic updates và walltime, quy định fairness trước experiment.
**Source:** uav_network/algorithms/baselines/canonical_continuous.py:113 — self.policy_delay = int(a.policy_delay)

### C25 [P2 / PERFORMANCE_RISK] CPU replay D2H H2D và pinned allocation mỗi sample
**Nguyên nhân:** Replay lấy mẫu CPU rồi pin_memory và to(device) mỗi minibatch.
**Hậu quả:** Có thể CPU↔GPU băng thông là nút cổ chai.
**Khắc phục/kiểm định:** Profile sample_ms transfer_ms optimizer_ms GPU utilization.
**Source:** scripts/gpu/v141_cpu_only_replay.py:41 — pinned = batch[key].pin_memory()

### C26 [P1 / POLICY_FAILURE] Năm launcher vượt chính sách 500 dòng
**Nguyên nhân:** Git project policy check hard-fails khi 5 scripts GPU hơn 500 lines.
**Hậu quả:** CI full policy gate bị block dù source syntax đúng.
**Khắc phục/kiểm định:** Refactor shared helpers có test tương đương và giữ core frozen; không nới policy vô cớ.
**Source:** scripts/gpu/run_v149_audited_rollout.py:36 — def main() -> int:

### C27 [P1 / REGRESSION_FAILURE] Test cũ hardcode 30 algorithm Python files, hiện có 34
**Nguyên nhân:** V147 V149 thêm 4 optional modules nhưng test V122/V123/V127/V132 vẫn count toàn tree.
**Hậu quả:** 4 tests FAIL dù frozen subset SHA có thể nguyên vẹn.
**Khắc phục/kiểm định:** Assert 30 frozen manifest paths byte-identical, tách extension modules khỏi exact count.
**Source:** tests/test_v123_gimbal_action_contracts.py:112 — assert len(algos)==30

### C28 [P1 / PACKAGING_FAILURE] Thiếu output V127 pilot theo path tests
**Nguyên nhân:** Snapshot không mang outputs/v127_audit_and_action_pilot bị .gitignore bỏ.
**Hậu quả:** Hai V128 evidence tests FileNotFoundError, không thể reproduce từ ZIP.
**Khắc phục/kiểm định:** Đóng gói read-only fixture provenance hoặc skip có lý do riêng cho artifact-only assertions.
**Source:** tests/test_v128_scenario_evidence_contracts.py:24 — PILOT = ROOT / 'outputs/v127_audit_and_action_pilot/V127_ACTION_PILOT_CRN_RESULTS.json'

### C29 [P1 / PACKAGING_FAILURE] Thiếu V136 frozen lineage report ở parent reports
**Nguyên nhân:** Test V137 mở ROOT.parent/reports/V136_FROZEN_SOURCE_LINEAGE_SHA256.json không có.
**Hậu quả:** Bộ test 33 frozen paths lỗi FileNotFoundError trước khi kiểm checksum.
**Khắc phục/kiểm định:** Kèm report đúng SHA trong archive hoặc đưa test fixture độc lập.
**Source:** tests/test_v137_benchmarl_curve_protocol.py:125 — frozen=json.loads((ROOT.parent/"reports/V136_FROZEN_SOURCE_LINEAGE_SHA256.json").read_text())["frozen33_hashes"]

### C30 [P1 / CONFIRMED_STATIC] V149 runner result metadata còn version V87
**Nguyên nhân:** version value là world lineage chứ không phải training release V149.
**Hậu quả:** Người đọc logs có thể gán nhầm kết quả cho V87.
**Khắc phục/kiểm định:** Ghi scenario_version, runner_version, code_hash riêng.
**Source:** scripts/gpu/run_v149_audited_rollout.py:140 — "status": "RUNNING", "version": "V87", "envs": args.envs, "steps": args.steps,

### C31 [P1 / CONFIRMED_STATIC] Mặc định validation/test cadence khác kỳ vọng 100 episodes/100 steps
**Nguyên nhân:** Validation 4 episodes khi eval-interval bật, không tự là 100/100 hay 1000 final.
**Hậu quả:** Không trùng protocol benchmark đã thảo luận.
**Khắc phục/kiểm định:** Pin --validation-episodes 100 --eval-interval 100 --eval-episodes 1000 theo budget thực.
**Source:** scripts/gpu/run_v149_audited_rollout.py:77 — parser.add_argument("--validation-episodes", type=int, default=4)

### C32 [P2 / METHODOLOGY_RISK] Default E1024 900 vector step + UTD1 chỉ khoảng 770 learner updates
**Nguyên nhân:** Warmup threshold 131072 transitions khoảng 128 vector steps; tối đa gần 773 updates sau warmup.
**Hậu quả:** Không thể mong hội tụ 20k episodes hoặc 100k updates theo default.
**Khắc phục/kiểm định:** Tăng training budget được đánh dấu rõ sau canary, đo actual updates.
**Source:** scripts/gpu/run_v149_audited_rollout.py:49 — parser.add_argument("--learning-starts", type=int, default=131072)

### C33 [P2 / SCIENTIFIC_LIMITATION] Bản đồ 1km XY và altitude cố định không phải full 3D trajectory RL
**Nguyên nhân:** Action hai velocity XY, sensor 3D occlusion; Z không được policy điều khiển.
**Hậu quả:** Không suy diễn learned altitude/path 3D motion từ experiment.
**Khắc phục/kiểm định:** Ghi rõ fixed altitude 50m và 2D control with 3D sensing effects.
**Source:** research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml:38 — enable_3d_sensing_occlusion: true

### C34 [P2 / NUMERICAL_RISK] DS mass normalization high-conflict underflow chưa chứng minh giải quyết trên GPU
**Nguyên nhân:** V149 float64 reference không thay mass kernel raw_u16; path vacuous tại gần zero có thể làm mất conflict.
**Hậu quả:** False-negative/uncertainty bias khi high conflict.
**Khắc phục/kiểm định:** Test FP32/FP64 adversarial counts, Warp parity, no hidden truth.
**Source:** research/zhang_xue/src/zhang_xue/gpu/v149_ds_reference.py:28 — den=mf_num+me_num+mu_num  # NOT 1-K (float cancellation)

### C35 [P2 / NUMERICAL_RISK] False-positive evidence unlatch cần thống kê thực
**Nguyên nhân:** enable_fp_unlatch true nhưng không có kết quả FPR/FNR robust seeds ở mã.
**Hậu quả:** Không được gọi always latched, cũng không được claim đã loại false alarm.
**Khắc phục/kiểm định:** Tách threshold/latch logs và Ablation multiple seeds.
**Source:** research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml:40 — enable_fp_unlatch: true

### C36 [P2 / HARDWARE_LIMIT] Vast mới RAM31GiB 12GB VRAM driver550 CUDA12.4
**Nguyên nhân:** Cùng 1024 env và 2048 batch vẫn có thể vướng GPU VRAM/CPU peak dù CUDA initialization pass.
**Hậu quả:** Cần GPU full learner end-to-end, profiling và reserve disk.
**Khắc phục/kiểm định:** Ghi actual GPU memory, CPU RSS, throughput và abort on failure.
**Source:** scripts/gpu/run_v149_audited_rollout.py:42 — parser.add_argument("--envs", type=int, default=1024)

### C37 [P2 / SAFETY_LIMIT] Warp safety shield 66 candidate có thể can thiệp cao
**Nguyên nhân:** Safety may zero/modify proposed action and gradient objective remains on raw action.
**Hậu quả:** Policy có thể collapse/saturate dù collision rate0.
**Khắc phục/kiểm định:** Report safety intervention shield_cost, before/after action, independent safety tests.
**Source:** research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml:19 — uav_safe_distance_m: 50.0

### C38 [P1 / REPRODUCIBILITY_LIMIT] Resume exact parity chưa được chứng minh cho joint Warp+Torch toàn E1024
**Nguyên nhân:** P02 saves RNG/world/replay yet cross-run bitwise parity may fail due GPU async kernels or different hardware and version.
**Hậu quả:** Checkpoint loaded không đảm bảo identical sequence nếu ABI/driver khác.
**Khắc phục/kiểm định:** Test interrupted vs uninterrupted 3-way checksum and world actions on new Vast.
**Source:** scripts/gpu/p02_run_state.py:239 — restore_warp(world,bundle['world_state'])

### C39 [P2 / METHODOLOGY_RISK] Seed validation and heldout disjoint by seed but not necessarily coverage independent
**Nguyên nhân:** Pairwise distinct initial seeds validated; time-based world traces and chosen checkpoint also cần train split leakage audit.
**Hậu quả:** Overfitting by repeated validation and misleading heldout.
**Khắc phục/kiểm định:** Log seed schedules per episode and never peek final for selection.
**Source:** scripts/gpu/run_v149_audited_rollout.py:95 — if args.validation_seed == args.eval_seed or args.validation_seed == args.seed or args.eval_seed == args.seed:

### C40 [P1 / CONFIRMED_RUNTIME] Vast đã cài W&B HF nhưng thiếu token để upload online
**Nguyên nhân:** Đã cài wandb và huggingface_hub trong Venv mới, cả WANDB_API_KEY và HF_TOKEN hiện không được thiết lập.
**Hậu quả:** Online tracking/upload chưa thể thử thật, chưa có run ID.
**Khắc phục/kiểm định:** Cấp token qua secret env ngoài source, chạy canary trước khi chạy production.
**Source:** requirements.txt:18 — pytest==9.2.0

### C41 [P2 / SCIENTIFIC_LIMITATION] Physically different RF noise values across baseline vs stress
**Nguyên nhân:** Baseline V103 has 4.3895e-13 W; stress profiles can use khoảng 4e-11 W.
**Hậu quả:** Cross-scenario PDR/delivery comparisons cannot be attributed solely to policy.
**Khắc phục/kiểm định:** Freeze baseline and profile table with exact noise and seed.
**Source:** research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml:36 — mac_noise_power_w: 4.38957709293155e-13

### C42 [P2 / REPRODUCIBILITY_LIMIT] Runtime scenario overrides permit silently altering frozen scenario without editing YAML
**Nguyên nhân:** --scenario-set passes into from_yaml, while SHA is raw file hash.
**Hậu quả:** If report only file SHA, overrides produce different environment with identical source SHA.
**Khắc phục/kiểm định:** Persist sorted scenario_set, resolved params and command line, validate frozen profile.
**Source:** scripts/gpu/run_v149_audited_rollout.py:230 — scenario_overrides=tuple(args.scenario_set), **overrides,

### C43 [P1 / OPERATIONAL_LIMIT] Vast GPU experiments require explicit experimental physics acknowledgement
**Nguyên nhân:** Runner fails closed without --allow-experimental-physics.
**Hậu quả:** Copy-paste training command from legacy docs may block at startup.
**Khắc phục/kiểm định:** Use acknowledged flag only after reviewing V83 scope, do not remove gate.
**Source:** scripts/gpu/run_v149_audited_rollout.py:192 — if not args.allow_experimental_physics:

### C44 [P2 / QUALITY_LIMIT] Skipped 33 tests leave CUDA and optional gates uncovered in full CPU run
**Nguyên nhân:** Skip means feature/test path not exercised, not pass.
**Hậu quả:** Do not claim all modules validated by 795 passed counts.
**Khắc phục/kiểm định:** Run GPU-specific and cloud integration tests separately with markers and evidence logs.
**Source:** tests/test_v149_ds_reference.py:8 — def test_high_conflict_not_accidental_vacuous():

### C45 [P2 / OPERATIONAL_LIMIT] Versioned duplicate runners can launch different experiments from same source tree
**Nguyên nhân:** V140 V141 V145 V147 V149 entrypoints coexist, defaults differ.
**Hậu quả:** Easy to use wrong runner/hyperparameters inadvertently.
**Khắc phục/kiểm định:** Expose one explicit documented entrypoint and fingerprint per run; no deletion of historical code.
**Source:** scripts/gpu/run_v145_core_r500k_rollout.py:36 — def main() -> int:

### C46 [P2 / SCIENTIFIC_LIMITATION] Learned relay/route selection is not part of XY-only canonical
**Nguyên nhân:** Canonical comm destination generated by deterministic rule/mask rather than actor trainable action.
**Hậu quả:** Do not claim RL route performance gains as physics effect.
**Khắc phục/kiểm định:** Keep comm heuristic as baseline, create separate experiment branch for additional actions.
**Source:** uav_network/algorithms/baselines/canonical_continuous.py:13 — - event_driven_comm_action_*: Zero-oracle rule-based MAC trigger using only the local

### C47 [P2 / QUALITY_LIMIT] Stale comments still reference seven-radio and earlier V84/V87
**Nguyên nhân:** Package metadata and CLI docstring predate active 6-UAV 2-action V103 scenario.
**Hậu quả:** Incorrect documentation can lead wrong reproduction decisions.
**Khắc phục/kiểm định:** Clarify lineage, prefer actual frozen YAML and runtime provenance, do not mutate study identity.
**Source:** pyproject.toml:8 — description = "MATD3 and MASAC learner cores for the new seven-radio UAV scenario"

### C48 [P1 / GPU_SMOKE_PASS] MATD3 MASAC E1024 B2048 đã chạy 7 updates trên Vast mới
**Nguyên nhân:** E1024 B2048 8 vector steps learning_starts2048, cả canonical MATD3 và V149 masked MASAC run hoàn tất CUDA.
**Hậu quả:** Chỉ chứng minh smoke hữu hạn, KHÔNG chứng minh học hội tụ hay full horizon900.
**Khắc phục/kiểm định:** Giữ log JSON nguồn, huấn luyện thực sau khi giải quyết policy/eval/resource/cloud.
**Source:** scripts/gpu/run_v149_audited_rollout.py:412 — metrics = {k: float(v) for k, v in learner.update(replay.sample(args.batch_size, target_device=args.learner_device)).items()}

## Kiểm thử và độ bao phủ

Lỗi Python syntax: []
Lỗi YAML parser: []
Source-location not matched: []

Xem logs, all source inventory, immutable SHA manifest, và original V149 release report. STATUS=UNVERIFIED không được diễn giải thành đã fix.
