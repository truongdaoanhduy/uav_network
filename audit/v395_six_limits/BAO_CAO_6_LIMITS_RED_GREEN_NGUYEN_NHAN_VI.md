# V395 CPU-first — 6 T3-LIMIT thực chứng từ ZIP người dùng trên nền V394 FULL SOURCE

Dùng **bản V394 đã kiểm toán toàn bộ 163 lượt/142 mã** làm baseline; gói ZIP V395 người dùng có 27 file là **PATCH**, không phải full source. Code hiện tại dùng **Neighbor82 production, không DSDV production**.

**Giới hạn chính thức:** Chỉ các mục **T3-LIMIT-03/04/05/06/07/10** trong lần làm này; không tuyên bố Track1/Track2/3 pending khác đã được sửa, không chạy Kaggle/Clore GPU.

## Kết quả kiểm tra CPU và môi trường

- `31 passed` tại `audit/v395_six_limits/evidence/FINAL_V395_31_AFTER_ALL_FIXES_CPU.log` (31 test V395 gốc).
- `68 passed` tại `audit/v395_six_limits/evidence/FINAL_V395_66_PLUS_V386_CPU.log` (Track1–3 mới + V386 + test đối kháng).
- `12 passed` bộ test riêng thực World, replay, checkpoint, Jacobian tại `audit/v395_six_limits/evidence/FINAL_NEW_12_ADVERSARIAL_AND_CONTRACT_CPU.log` (đã nằm trong 68).
- `4 passed` split-training checkpoint/resume cho 4 thuật toán *sau* sửa SHA source: `audit/v395_six_limits/evidence/FINAL_T3_LIMIT06_FOUR_ALGO_EXACT_RESUME_WITH_SOURCE_DIGEST_CPU.log` (đã nằm trong 31).
- `5/5 passed` canonical baseline+replay harness độc lập: `audit/v395_six_limits/evidence/GREEN_BASELINES_REPLAY_CPU.log`.
- `AST_PARSED_OK 1377 FAILED 0` Python files tại `audit/v395_six_limits/evidence/SOURCE_AST_PARSE_ALL_PYTHON_CPU.log`. AST parse không tương đương kernel compile CUDA.
- Môi trường remote Sandbox CPU: torch 2.7.1+cu126, Warp 1.18.0, CUDA driver unavailable, 0 GPU. `requirements.txt` project pins torch 2.7.1+cu118; không đổi requirements và **chưa cài/khởi chạy Clore**.
- `100x-solo-audit doctor` tìm thấy harness nhưng reviewer=none, chỉ dùng công cụ kiểm tra khả dụng; **không giả danh subagent/independent model review**.

## Phán quyết sáu mục

| Mục | Sau sửa và kiểm tra CPU | Còn mở / cần kiểm tra GPU |
|---|---|---|
| T3-LIMIT-03 | GPU→CPU host sync on Neighbor82 World actor path: `CPU_INSTRUMENTED_HOTPATH_FIXED__CUDA_DEFERRED` | Chưa chạy CUDA T4; CPU Tensor.bool instrumentation không phát hiện internal Warp kernel/driver synchronizations; strict_host_checks=False bỏ kiểm finite/range host, cần flags device và profiler CUDA. … |
| T3-LIMIT-04 | PDR matured, AoI, coverage, full energy, collision metrics: `REAL_NEIGHBOR82_CPU_MATURED_PDR_FIXED__GCS_AOI_AND_TRUE_COLLISIONS_NOT_IMPLEMENTED` | Horizon27 seed44 E1 luôn TX GCS: mature valid 1, offered 84, received 84, cutoff/matured PDR 100%. Đây là FIX đo lường trong scenario đối chứng, KHÔNG phải PDR policy học. Blackout age steps ≠ GCS Age… |
| T3-LIMIT-05 | Replay boundary overflow telemetry: `CPU_TELEMETRY_FIXED__LOSSLESS_REPLAY_OVERFLOW_NOT_FIXED` | Bài stress thực tế phát hiện ratio<1. Muốn đóng LOSSLESS cần tăng F theo vòng đời, lưu terminal bên ngoài, hoặc sampling policy không chọn bản ghi đã mất; phải định lượng bound turnover và VRAM trên T… |
| T3-LIMIT-06 | Exact full-session checkpoint/resume: `REAL_NEIGHBOR82_CPU_RESUME_FIXED__GPU_BITEXACT_NOT_PROVEN` | GPU Warp/Torch stream interaction, multi-day/E1024 replay/actual async-eval RNG not proven bit-exact. Checkpoints untrusted: torch.load(weights_only=False) executes pickle; only load checkpoints creat… |
| T3-LIMIT-07 | Radial-Tanh disk geometry MASAC: `CPU_MATH_AND_RUNNER_FIXED__CUDA_NUMERICS_UNPROVEN` | 2D radial map and Jacobian mathematically checked CPU; not necessarily a transform in original Zhang 2024 paper or standard BenchMARL MASAC default. Could affect objective/entropy and sample efficienc… |
| T3-LIMIT-10 | V386 UQ8.8 eta=0 test fixture failure: `CPU_TEST_FIX_VERIFIED__NO_PRODUCTION_BUG_SHOWN` | Test fixture now passes CPU; this does not demonstrate previous production UQ8.8 algorithm defect or GPU correctness. Retain guard for eta0 and skip premature claim that simulator math was corrected.… |

## Chi tiết nguyên nhân → thử bản vá → PASS hay chưa PASS

### T3-LIMIT-03 — GPU→CPU host sync on Neighbor82 World actor path

**Kết luận chính xác:** `CPU_INSTRUMENTED_HOTPATH_FIXED__CUDA_DEFERRED`.

**Lời tuyên bố V395 đầu vào:** 30–33 Tensor bool checks per step removed by strict_host_checks=False

**Lỗi thật / nguyên nhân gốc tái hiện:** V395 unified runner checked signature named strict while hop_observation95_v365 accepts strict_host_checks. Flag False never reached obs helper; real CPU World still performed 10 Tensor.__bool__ on reset +20 on step.

**Thay đổi đã thực hiện:** Forward exact strict_host_checks keyword; retain cached module signature; V395 guard-free hot path and one fewer observation read. CPU real World now 0 instrumented Tensor.__bool__/Tensor.item on reset+step.

**Source:** `baselines_clean/unified_e2e_train_eval_2xt4.py`, `research/zhang_xue/src/zhang_xue/learners/actor_adapter.py`, `scripts/gpu/network_peer_observation_v339.py`, `scripts/gpu/network_peer_observation_v347.py`, `scripts/gpu/train_joint_radio_v345.py`, `scripts/gpu/one_hop_world_v365.py`

**Bằng chứng RED/trước:** `audit/v395_six_limits/evidence/RED_T3_LIMIT03_REAL_WORLD_GPU_BOOL_SYNC_CPU_PROXY.log`

**Bằng chứng GREEN/sau:** `audit/v395_six_limits/evidence/GREEN_T3_LIMIT03_REAL_WORLD_ZERO_PYTHON_BOOL_CPU.log`, `audit/v395_six_limits/evidence/GREEN_T3_LIMIT03_TRAINER_TEST_CPU.log`, `audit/v395_six_limits/evidence/FINAL_V395_66_PLUS_V386_CPU.log`

**Chưa sửa/không được phép kết luận PASS vì:** Chưa chạy CUDA T4; CPU Tensor.bool instrumentation không phát hiện internal Warp kernel/driver synchronizations; strict_host_checks=False bỏ kiểm finite/range host, cần flags device và profiler CUDA. Không gắn nhãn end-to-end CUDA zero-sync.

### T3-LIMIT-04 — PDR matured, AoI, coverage, full energy, collision metrics

**Kết luận chính xác:** `REAL_NEIGHBOR82_CPU_MATURED_PDR_FIXED__GCS_AOI_AND_TRUE_COLLISIONS_NOT_IMPLEMENTED`.

**Lời tuyên bố V395 đầu vào:** Terminal evaluation captures real matured PDR + AoI + target coverage + energy + collision before reset

**Lỗi thật / nguyên nhân gốc tái hiện:** V395 passed terminal_worlds=np.uint8 to reader requiring np.bool_, then broad except swallowed failure and silently reported non-matured proxy PDR. Used DS gcs_min_u (ignorance) as AoI, v288_discoveries one-step count as coverage, radio Joules only as total energy, failed flag as collision count.

**Thay đổi đã thực hiện:** Use bool completion mask; call real network cohort maturity PDR once post-loop; propagate metrics exceptions; return PDR=None when no valid mature denominator; record valid+invalid+unmatured counts; GCS TP/truth coverage; battery total debit flight+radio; blackout age in steps and geometry-risk flags are labeled honestly, not falsely GCS AoI or actual impacts. Device accumulators preserved in evaluation horizon loop.

**Source:** `baselines_clean/unified_e2e_train_eval_2xt4.py`, `tests/test_v395_six_limit_real_regressions.py`

**Bằng chứng RED/trước:** `audit/v395_six_limits/evidence/RED_T3_LIMIT04_METRICS_REAL_NEIGHBOR82_CPU.log`

**Bằng chứng GREEN/sau:** `audit/v395_six_limits/evidence/GREEN_T3_LIMIT04_REAL_NEIGHBOR82_METRICS_CPU.log`, `audit/v395_six_limits/evidence/GREEN_T3_LIMIT04_NO_GCS_OFFERS_RETURNS_NONE_CPU.log`, `audit/v395_six_limits/evidence/FINAL_V395_66_PLUS_V386_CPU.log`

**Chưa sửa/không được phép kết luận PASS vì:** Horizon27 seed44 E1 luôn TX GCS: mature valid 1, offered 84, received 84, cutoff/matured PDR 100%. Đây là FIX đo lường trong scenario đối chứng, KHÔNG phải PDR policy học. Blackout age steps ≠ GCS Age of Information đầy đủ; safety geometry risk ≠ collision thực. Chưa GPU/long horizon/early terminal và đánh giá policy đã train.

### T3-LIMIT-05 — Replay boundary overflow telemetry

**Kết luận chính xác:** `CPU_TELEMETRY_FIXED__LOSSLESS_REPLAY_OVERFLOW_NOT_FIXED`.

**Lời tuyên bố V395 đầu vào:** boundary_overflow_count and last_valid_sample_ratio added; replay fully protected

**Lỗi thật / nguyên nhân gốc tái hiện:** With F boundary ring and more than F live terminal writes, old boundary next observations overwritten. Existing valid_mask masks such entries; new counters detect (but do NOT preserve) evicted transitions. Missing valid sample decreases effective batch.

**Thay đổi đã thực hiện:** Keep submitted V395 nonblocking telemetry, CPU counters and state_dict; boundary stress confirms counter >0, last valid ratio <1, valid_mask contains False. Consumers use valid_mask in canonical optimizers. Report explicitly that this is detection and masking, not lossless capacity increase.

**Source:** `baselines_clean/gpu_ring_replay_1m_fp32.py`, `baselines_clean/test_unified_e2e_v395.py`, `tests/test_v395_six_limit_real_regressions.py`

**Bằng chứng RED/trước:** `audit/v395_six_limits/original_research_and_audits_unmodified/research_and_audits/VERIFICATION_LOOP_LOG_VI.md`

**Bằng chứng GREEN/sau:** `audit/v395_six_limits/evidence/FINAL_V395_31_AFTER_ALL_FIXES_CPU.log`, `audit/v395_six_limits/evidence/ALL_NEW_REAL_WORLD_ADVERSARIAL_CPU.log`, `audit/v395_six_limits/evidence/FINAL_NEW_12_ADVERSARIAL_AND_CONTRACT_CPU.log`, `audit/v395_six_limits/evidence/GREEN_BASELINES_REPLAY_CPU.log`

**Chưa sửa/không được phép kết luận PASS vì:** Bài stress thực tế phát hiện ratio<1. Muốn đóng LOSSLESS cần tăng F theo vòng đời, lưu terminal bên ngoài, hoặc sampling policy không chọn bản ghi đã mất; phải định lượng bound turnover và VRAM trên T4. Replay E1024×T977×batch2048 chưa chạy GPU.

### T3-LIMIT-06 — Exact full-session checkpoint/resume

**Kết luận chính xác:** `REAL_NEIGHBOR82_CPU_RESUME_FIXED__GPU_BITEXACT_NOT_PROVEN`.

**Lời tuyên bố V395 đầu vào:** World export/load and full agent, replay, RNG atomic checkpoint permit bit-exact resume

**Lỗi thật / nguyên nhân gốc tái hiện:** V395 World exported horizon/seed but did not validate on load; incompatible horizon 10→17 and seed44→45 silently loaded if array keys shapes agreed. Runner only checked algo, not E/T/seed, UTD, geometry, eval behavior or source.

**Thay đổi đã thực hiện:** Validate World full params, horizon, seed, routing profile, source digest, ACK mode; runner full experiment contract (excluding path and extendable outer_steps) and baseline code SHA256, fail before mutation. Real CPU World 252-array state restored then 3-step bitwise transitions equal, wrong horizon/seed rejected; 4 algorithms split CPU6 vs CPU3+3 test pass.

**Source:** `scripts/gpu/one_hop_world_v365.py`, `baselines_clean/unified_e2e_train_eval_2xt4.py`, `tests/test_v395_six_limit_real_regressions.py`

**Bằng chứng RED/trước:** `audit/v395_six_limits/evidence/RED_T3_LIMIT06_REAL_WORLD_RESUME_CONTRACT_CPU.log`

**Bằng chứng GREEN/sau:** `audit/v395_six_limits/evidence/GREEN_T3_LIMIT06_REAL_WORLD_RESUME_CONTRACT_CPU.log`, `audit/v395_six_limits/evidence/FINAL_T3_LIMIT06_FOUR_ALGO_EXACT_RESUME_WITH_SOURCE_DIGEST_CPU.log`, `audit/v395_six_limits/evidence/FINAL_NEW_12_ADVERSARIAL_AND_CONTRACT_CPU.log`

**Chưa sửa/không được phép kết luận PASS vì:** GPU Warp/Torch stream interaction, multi-day/E1024 replay/actual async-eval RNG not proven bit-exact. Checkpoints untrusted: torch.load(weights_only=False) executes pickle; only load checkpoints created by trusted code. Old V395 checkpoints lacking new contract are intentionally rejected, need controlled migration.

### T3-LIMIT-07 — Radial-Tanh disk geometry MASAC

**Kết luận chính xác:** `CPU_MATH_AND_RUNNER_FIXED__CUDA_NUMERICS_UNPROVEN`.

**Lời tuyên bố V395 đầu vào:** R2→open unit disk exact log determinant and both box/radial policy selection

**Lỗi thật / nguyên nhân gốc tái hiện:** V395 CLI --xy-geometry radial_disk was passed to FlashMASAC only, not canonical masac (runner instantiated box always). Random warmup uniformly sampled XY square; test E128×6 gave 172/768 out-of-unit-disk actions despite radial policy selected.

**Thay đổi đã thực hiện:** Wire xy_geometry through CanonicalMASACFP32; sample warmup XY uniformly in unit disk via r=sqrt(U), θ=2πV when selected; confirm both box and radial in runner; independent float64 autograd 2×2 Jacobian comparisons, FP32 finite-diff tests, 31 V395 suite pass.

**Source:** `baselines_clean/unified_e2e_train_eval_2xt4.py`, `baselines_clean/masac_benchmarl_fp32.py`, `baselines_clean/flash_masac_dist_fp32.py`, `tests/test_v395_six_limit_real_regressions.py`

**Bằng chứng RED/trước:** `audit/v395_six_limits/evidence/RED_T3_LIMIT07_RUNNER_IGNORES_RADIAL_DISK_CPU.log`, `audit/v395_six_limits/evidence/RED_T3_LIMIT07_WARMUP_SQUARE_OUTSIDE_DISK_CPU.log`

**Bằng chứng GREEN/sau:** `audit/v395_six_limits/evidence/GREEN_T3_LIMIT07_CANONICAL_MASAC_GEOMETRY_CPU.log`, `audit/v395_six_limits/evidence/GREEN_T3_LIMIT07_WARMUP_UNIT_DISK_CPU.log`, `audit/v395_six_limits/evidence/FINAL_V395_31_AFTER_ALL_FIXES_CPU.log`, `audit/v395_six_limits/evidence/FINAL_NEW_12_ADVERSARIAL_AND_CONTRACT_CPU.log`

**Chưa sửa/không được phép kết luận PASS vì:** 2D radial map and Jacobian mathematically checked CPU; not necessarily a transform in original Zhang 2024 paper or standard BenchMARL MASAC default. Could affect objective/entropy and sample efficiency; only real T4 long training / comparative seeds can validate convergence or speed. GPU precision near tanh saturation unmeasured.

### T3-LIMIT-10 — V386 UQ8.8 eta=0 test fixture failure

**Kết luận chính xác:** `CPU_TEST_FIX_VERIFIED__NO_PRODUCTION_BUG_SHOWN`.

**Lời tuyên bố V395 đầu vào:** Fixed V386 testcase by preserving eta=0 parameter guard and ledger source GCS index

**Lỗi thật / nguyên nhân gốc tái hiện:** Original V386 test forced static_raw_count=False UQ8.8 and ds_aoi_eta=0, which correctly raises ValueError in mission_v79_parameters.py. Also source test incorrectly probed UAV row instead of GCS row.

**Thay đổi đã thực hiện:** V395 test scenario uses admissible eta=0.02 and GCS ledger destination=6 index; Xue blackout behavior still enabled. Production eta=0 UQ8.8 guard unchanged; before 1 failed, after 2 passed.

**Source:** `tests/test_v386_w5_uq88_count_reward.py`

**Bằng chứng RED/trước:** `audit/v395_six_limits/evidence/RED_BEFORE_T3_LIMIT10_V386_CPU.log`

**Bằng chứng GREEN/sau:** `audit/v395_six_limits/evidence/GREEN_T3_LIMIT10_PATCHED_CPU.log`, `audit/v395_six_limits/evidence/FINAL_V395_66_PLUS_V386_CPU.log`

**Chưa sửa/không được phép kết luận PASS vì:** Test fixture now passes CPU; this does not demonstrate previous production UQ8.8 algorithm defect or GPU correctness. Retain guard for eta0 and skip premature claim that simulator math was corrected.

## Những điều không thể suy ra từ các kiểm thử

- **0 `Tensor.__bool__`/`.item()` bằng CPU instrumentation** không đồng nghĩa toàn bộ native CUDA runtime không đồng bộ. Cần CUDA profiling thật, Warp ↔ Torch streams, nvidia-smi & memory peak.
- **Telemetry replay** phát hiện mất boundary, **chưa ngăn mất** transition trong stress; `valid_mask` tránh học từ mẫu corrupt, có thể làm giảm effective batch. F=32768 chưa benchmark trên T4.
- **Đánh giá GCS 84/84=100%** là agent rule-based luôn hướng TX tới GCS, không phải kết quả học của bất kỳ MATD3/MASAC nào. PDR hợp lệ ở episode đó, không ngoại suy sang policy reward.
- **AoI trong bản vá này là blackout-uav freshness age (steps)**; metric **GCS AoI đầy đủ** vẫn chưa được định nghĩa+đo chuẩn. `eval_collision_rate` chỉ là an toàn hình học (`safety_reason` risk flag), **không chứng minh va chạm thật**.
- **Bit-exact CPU** thực World 3 tiếp bước và synthetic training split 4 algorithms, **chưa chứng minh** GPU resume với CUDA streams, concurrent execution và long-training.
- **Radial-Tanh** CPU tự đối chiếu Jacobian, không có căn cứ nói chính Zhang/Xue dùng transform này, và không có phép đo hội tụ dài/seed/statistics/Q1 đến lúc này.
- Sửa test `eta=0` chỉ thay **dữ liệu kiểm thử**, không thay đổi scientific domain code hoặc cho phép eta=0 trong UQ8.8.
- **Không chạy GPU Clore** vì người dùng yêu cầu CPU trên Sandbox xong mới tính phần GPU. Không ghi giả `T4 PASS`.

## Trình tự tái hiện

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=.:research/zhang_xue/src
python -m pytest -q tests/test_v395_six_limit_real_regressions.py
python -m pytest -q baselines_clean/test_unified_e2e_v395.py
python -m pytest -q tests/test_v395_*.py tests/test_v386_w5_uq88_count_reward.py
python baselines_clean/test_baselines_and_replay.py
```

`requirements.txt` dành cho môi trường CUDA x86_64; **trên CPU-only** có thể cần dùng `requirements/cpu.txt` để tránh cài CUDA không cần thiết. Các log đã chạy ở venv/Conda của Sandbox hiện hữu, khác wheel CUDA được pin.

## Toàn bộ tài liệu gốc và bằng chứng lâu dài

- Original user ZIP SHA256 giữ nguyên tại `audit/v395_six_limits/ORIGINAL_V395_USER_SUBMITTED_PATCH_AND_EVIDENCE_20261211.zip`.
- Tất cả các report văn bản nguồn V395 được giải nén byte-identical tại `audit/v395_six_limits/original_research_and_audits_unmodified/`.
- Toàn bộ hồ sơ 111 D1–D5 + 21 Track1 tái thẩm định + 31 Track2 + Track3 14/10 từ **full V394** nằm trong `audit/end_to_end/` và `audit/track*/` của ZIP cuối.
- `audit/v395_six_limits/evidence/` lưu script tự chạy, RED và GREEN logs độc lập; không có log nào khẳng định CUDA PASS.
- `audit/v395_six_limits/V395_6_LIMITS_STATUS_ROOT_CAUSE_EVIDENCE.json` dùng để máy đọc trạng thái từng mục.

## Rủi ro tiếp theo

Cần thử trên GPU thật về cấu trúc Warp CUDA, T4 16GiB VRAM + replay E1024, stream synchronization, kernel compilation, FP32 radial tail saturation, replay overwrites / user action guard. Sau đó nghiên cứu empirical convergence ít nhất nhiều seeds; chưa thể kết luận paper-grade optimality/chạy 2×T4.
