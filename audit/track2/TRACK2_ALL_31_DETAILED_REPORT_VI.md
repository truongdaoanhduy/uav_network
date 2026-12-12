# V394 TRACK 2 — 31/31 mục: kiểm toán toán học MATD3/MASAC, sửa code CPU, lý do chưa hoàn thành

**Nguồn chính xác**: `audit/track2/reference_input/track2_adjudicated.md`, `track2_A.md`, `track2_B.md`, `upstream_refs.md` (nguyên bản user ZIP).

> Đây là đánh giá dựa trên bản adjudication do người dùng cung cấp + tự kiểm toán source và kiểm thử thật trên Sandbox. Không có GPU driver, **không được gọi CUDA parity PASS**. Cùng một AI tự sửa và tự kiểm, không phải đánh giá độc lập của 2 mô hình. Mặc định production Neighbor82, DSDV chỉ legacy.

## A. Kết luận / phạm vi code

- **31/31 mã gốc được đối chiếu**. Trạng thái (không phải toàn bộ lỗi đã fix ở mọi module): {'CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED': 18, 'PARTIAL_CPU_VERIFIED_OPEN': 9, 'CANONICAL_AND_LEGACY_CPU_PATCHED': 2, 'REJECTED_NO_CODE_CHANGE': 2}.
- **2 REJECTED**: T2-21 SAC target critic vẫn cập nhật sau critic update là đúng; T2-31 MASAC dùng teammate chính sách hiện tại chứ không phải replay. Không đếm là thiếu sót.
- **Legacy V344 trực tiếp sửa** T2-13 (thứ tự Gumbel mask) và T2-24 (RNG global). **Các baseline/learner cũ khác không bị silently rewrite**; chuẩn mới nằm tại `baselines_clean/` và launcher Track3.
- **Baseline new canonical** MATD3/MASAC strict FP32, 6 UAV/Neighbor82, shared/independent actor & critic, 4D/5D + 8 action, dead/silent masks, Bellman term-vs-trunc, MASAC double temperature and per-alive entropy.
- **Sửa mới có bằng chứng đỏ→xanh**: Adam optimizer cần mask cả momentum m/v/step khi UAV chết, replay-invalid critic không được trôi; fixed RF head không được tính MASAC entropy; actor và critic dùng action range 0.025–0.1W đồng nhất World.
- **Tối ưu GPU**: masked optimizer correctness là code FP32 tensor-only nhưng **không fused** (thay fused Adam từ Track3); chưa test throughput trên Tesla T4, chưa tuyên bố zero-sync toàn hệ.

## B. Toán học cần giữ đúng

MATD3 target: `r + gamma*(1-terminated)*min(targetQ1,targetQ2)` với target continuous Gaussian smoothing (std0.2/clip0.5) và **valid-masked argmax** rời rạc tất định. Actor update chậm delay2; counterfactual independent chỉ thay action i, teammates từ replay.

MASAC target: `r + gamma*(1-terminated)*(min(targetQ1,targetQ2) - sum_alive(alpha_c*log_pi_c + alpha_d*log_pi_d))`, trong đó `log_pi_d` là kỳ vọng Shannon được mask; teammates independent từ **current pi.detach()**. `TanhNormal` không chiếu đĩa vào log_density vì Jacobian projection suy biến; World xử lý giới hạn XY. MASAC chi phí exact K-enumeration tùy chọn chưa triển khai.

Optimizer FP32 masked: `where(active,Adam(...),old)` áp dụng đồng bộ cho **parameter, momentum1, momentum2, per-agent step**, test số so sánh trực tiếp PyTorch Adam active-case và 3 Adam per-agent masks; dead actor zero gradient **không đủ** nếu không ngăn momentum. Khi valid replay trống, online/target critics không được thay đổi.

Power ABI: bình thường `p_policy=[-1,1]` vào World map [.025,.1]W. Nếu cố định HELLO/DATA, adapter chèn *hằng số* trong executed action, MASAC density bỏ chiều fixed và giảm `target_entropy_c` theo số chiều còn học; đặc tả chọn không đếm entropy của Dirac fixed dimension.

## C. Toàn bộ 31 kết quả theo đúng thứ tự gốc

### T2-01 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Legacy Vanilla action/target/alpha không mask UAV chết, gradient có thể lệch.

**Code sửa / bằng chứng CPU:** Canonical MATD3/MASAC che alive ở act, target, entropy và actor loss; masked optimizer ngăn cả momentum drift sau warm-up.

**Chưa xong / vì sao:** Legacy vanilla.py/vanilla_masac.py chưa sửa tại chỗ; GPU behavior chưa xác minh.

**Log chứng minh:** `audit/track2/RED_ALGO_MOMENTUM_FP32_ABI_CPU.log`, `audit/track2/GREEN_STAGE2_ALGO_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-02 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Legacy vanilla dùng done cho bootstrap nên time-limit truncation làm mất critic target.

**Code sửa / bằng chứng CPU:** Canonical chỉ dùng terminated cho Bellman; replay Track3 giữ terminated/truncated riêng và bit-exact next_obs.

**Chưa xong / vì sao:** Legacy vanilla chưa migrate; không xác minh CUDA parity.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track3/GREEN_REPLAY_STAGE1_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-03 — PARTIAL_CPU_VERIFIED_OPEN
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Legacy core 2/3D action và D=7 trái với Neighbor82 C4/C5 D8, kênh fixed không khớp critic.

**Code sửa / bằng chứng CPU:** Canonical Neighbor82ActionAdapter hỗ trợ C4/C5 D8, dead RF=-1, fixed_hello/fixed_data, cap 100mW; MASAC bỏ entropy fixed head; RED->GREEN.

**Chưa xong / vì sao:** Fixed-head actor MLP vẫn sinh raw logits cho tọa độ fixed (không gradient) thay vì lược tham số; các core legacy 2/3D chưa đổi và GPU chưa đo.

**Log chứng minh:** `audit/track2/RED_FIXED_HEAD_ENTROPY_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/GREEN_STAGE2_ALGO_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-04 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Các actor legacy trừ HybridMATD3V344 thiếu projection XY disk, critic học action ngoài khả thi.

**Code sửa / bằng chứng CPU:** MATD3 canonical project_xy=True khả vi; MASAC giữ TanhNormal không projection để tránh Jacobian suy biến; World áp ràng buộc vận động.

**Chưa xong / vì sao:** Khác biệt support MASAC/XY world đang là tradeoff nghiên cứu; chưa chứng minh density policy thực thi sau projection.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-05 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** MASAC canonical_continuous trước đây chỉ trừ entropy của một UAV dù Q thưởng nhóm.

**Code sửa / bằng chứng CPU:** MASAC canonical dùng team_next_ent.sum(-1) qua toàn UAV sống, target critic kiểm thử bằng oracle số độc lập.

**Chưa xong / vì sao:** Legacy canonical_continuous.py chưa rewrite.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-06 — PARTIAL_CPU_VERIFIED_OPEN
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Legacy V344 nhiều boolean/float/.numpy GPU sync, 12 Adam, CPU replay; Track3 mới không chứng minh zero-sync toàn hệ.

**Code sửa / bằng chứng CPU:** Có canonical Torch-first World/replay, tensor-only masks và optimizer tự viết FP32, no host sync trong masked step API.

**Chưa xong / vì sao:** Optimizer mới không còn fused Adam (chi phí CUDA chưa đo); toàn bộ Warp/World CUDA sync/throughput vẫn chưa audit bằng GPU profiler.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-07 — PARTIAL_CPU_VERIFIED_OPEN
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Dead-agent actor loss=0 không bảo đảm Adam state/momentum không làm trôi tham số, hardcode ref 6x95.

**Code sửa / bằng chứng CPU:** Test warm momentum cho independent/shared actor; ZeroDriftMaskedAdamFP32 mask theo UAV ngăn drift tham số + optimizer state.

**Chưa xong / vì sao:** Legacy benchmarl_matd3_reference.py chưa sửa; canonical mặc định 6x90 cho Neighbor82, GPU benchmark chưa đo.

**Log chứng minh:** `audit/track2/RED_ALGO_MOMENTUM_FP32_ABI_CPU.log`, `audit/track2/GREEN_STAGE2_ALGO_CPU.log`, `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-08 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Legacy target rời rạc bơm Gumbel noise, double log_softmax clamp làm gradient thiếu ổn định.

**Code sửa / bằng chứng CPU:** Canonical MATD3 target deterministic valid-masked argmax, only continuous Gaussian smoothing; ST masked Gumbel dùng trong actor.

**Chưa xong / vì sao:** Legacy matd3/learner.py vẫn nguyên vẹn làm đối chứng, chưa chạy upstream packet-scale differential.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-09 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Vanilla GPUHybridReplay dùng FP16 và sao chép obs/state, double storage và host validation.

**Code sửa / bằng chứng CPU:** Track3 GpuRingReplayFP32 fail closed FP16, không lưu state full duplicate, 1,000,448 slot có frontier pending_next; strict FP32 tests.

**Chưa xong / vì sao:** Vanilla FP16 experiment giữ nguyên, full GPU memory/OOM chưa đo; boundary F có tỷ lệ invalid khi churn quá F.

**Log chứng minh:** `audit/track3/RED_REFERENCE_REPLAY_CPU.log`, `audit/track3/GREEN_REPLAY_STAGE1_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-10 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Legacy alpha_d đếm cả state chỉ một lựa chọn SILENT, làm loãng gradient.

**Code sửa / bằng chứng CPU:** MASAC canonical dùng multi_opt=alive & valid_count>1 cho cnt và gradient; 10 bước warm momentum + 5 bước multi_opt rỗng không đổi alpha optimizer state.

**Chưa xong / vì sao:** Legacy masac/learner.py không migrate; CUDA graph/compile chưa nghiệm thu.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-11 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Legacy LOG_STD_MIN -20 gây near-zero sigma/numeric instability.

**Code sửa / bằng chứng CPU:** Canonical MASAC clamp [-5,+2] với stable tanh log-Jacobian; kiểm thử dữ liệu extreme và FP32.

**Chưa xong / vì sao:** Legacy -20 config chưa đổi để giữ benchmark cũ; không có full-run numerical stability trên T4.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-12 — PARTIAL_CPU_VERIFIED_OPEN
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Legacy MASAC critic mở rộng N*K, double actor-forward chi phí lớn.

**Code sửa / bằng chứng CPU:** Canonical MASAC dùng một lần actor forward, ST-Gumbel 8-way và 1 critic forward shared; independent dùng N bmm counterfactual.

**Chưa xong / vì sao:** Chưa triển khai exact enumeration hybrid SAC tùy chọn; không chứng minh speed/FP32 CUDA kernel parity với upstream.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-13 — CANONICAL_AND_LEGACY_CPU_PATCHED
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Active HybridMATD3V344 masked logits -1e9 trước F.gumbel_softmax; noise vẫn áp vùng cấm.

**Code sửa / bằng chứng CPU:** Sửa trực tiếp V344: cộng Gumbel rồi mask, softmax+argmax ST; 2 RED -> GREEN cùng legacy G11 regressions.

**Chưa xong / vì sao:** GPU race/throughput chưa đo; no-op masks cần theo dõi all-invalid fail closed ở caller.

**Log chứng minh:** `audit/track2/RED_LEGACY_ACTIVE_HYBRID_CPU.log`, `audit/track2/GREEN_LEGACY_HYBRID_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-14 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Vanilla entropy dùng log(clamp_min) tạo gradient rò rỉ ở vùng xác suất 0.

**Code sửa / bằng chứng CPU:** Canonical MASAC tính log_softmax+where(valid, probs*logprob,0), rời rạc gradient masked test.

**Chưa xong / vì sao:** Vanilla old code nguyên vẹn; categorical entropy là Rao-Blackwell expectation, không phải sampled categorical logpi.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-15 — PARTIAL_CPU_VERIFIED_OPEN
**Phán quyết nguồn**: `CONSENSUS_CONFIRMED`.

**Nguyên nhân gốc:** Legacy actor encoder forward lặp, gradient clipping global ảnh hưởng chéo khi N critic.

**Code sửa / bằng chứng CPU:** Canonical bmm independent, clipping theo UAV; CPU CTDE frozen/independent tests và gradients dead validated.

**Chưa xong / vì sao:** Legacy matd3/learner.py & masac/learner.py còn lặp; new zero-drift optimizer có các Python ops/parameter, CUDA speed chưa đánh giá.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-16 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy continuous MASAC actor loss dùng teammates replay cũ, lệch Q^pi.

**Code sửa / bằng chứng CPU:** Hook Q forward thật chứng minh canonical MASAC counterfactual teammates lấy từ current pi.detach(), không lấy replay; MATD3 giữ replay.

**Chưa xong / vì sao:** Legacy continuous module không rewrite; cần upstream exact parity audit riêng.

**Log chứng minh:** `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-17 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy log_alpha unclamped, có thể overflow hoặc giảm về 0 khi log_std quá thấp.

**Code sửa / bằng chứng CPU:** Canonical BranchlessMaskedAdamFP32 kẹp [-10,2], log_std[-5,2], numerical and drift tests.

**Chưa xong / vì sao:** Legacy original vẫn không clamp; optimizer code mới CUDA unverified.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-18 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy critic requires_grad(False) không try/finally khi actor loss throws.

**Code sửa / bằng chứng CPU:** Canonical MATD3/MASAC dùng try...finally restore; 4 mode CPU test asserts requires_grad True after updates.

**Chưa xong / vì sao:** Exception path injected test chưa phủ hết runtime lỗi CUDA; legacy modules chưa sửa.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-19 — PARTIAL_CPU_VERIFIED_OPEN
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy MATD3 target critic EMA skip nếu actor skipped dù critic updated.

**Code sửa / bằng chứng CPU:** Canonical MATD3 cập nhật target theo delay nhưng target critic có mask valid sample; test critic target không drift khi replay invalid.

**Chưa xong / vì sao:** T2-19 yêu cầu policy-delay / actor-skip independence theo upstream còn có xung đột với target actor; chưa chứng minh đầy đủ mọi trường hợp actor-only skip; legacy matd3/learner.py chưa sửa.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-20 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy MASAC independent tính team entropy giống nhau N lần trong Python loop.

**Code sửa / bằng chứng CPU:** Canonical precompute team_next_ent 1 lần, broadcast vào N-Q targets; oracle 2 UAV alive xác nhận.

**Chưa xong / vì sao:** Legacy masac/learner.py vẫn Python loop.

**Log chứng minh:** `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-21 — REJECTED_NO_CODE_CHANGE
**Phán quyết nguồn**: `REJECTED`.

**Nguyên nhân gốc:** Đề xuất 2A coi soft critic target update sau actor skip là lỗi, trái cơ chế SAC.

**Code sửa / bằng chứng CPU:** Từ chối sửa logic: MASAC target_critic tracking online critics sau critic update là đúng; canonical target critic update mask valid critic, không phụ thuộc actor optimization.

**Chưa xong / vì sao:** REJECTED theo adjudicator gốc; không được tính là lỗi chưa sửa.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-22 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy entropy telemetry average bao gồm dead UAV làm loãng thống kê.

**Code sửa / bằng chứng CPU:** Canonical MASAC entitlement entropy_c/d numerator/denominator theo alive/multi_opt và valid sample; 4-mode CPU checks.

**Chưa xong / vì sao:** Telemetry cũ ở masac/learner.py chưa sửa; metric riêng có thể khác do mẫu không hợp lệ.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-23 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy masked logp dựa vào probs==0 do exp underflow chứ không che bằng valid mask.

**Code sửa / bằng chứng CPU:** Canonical `where(valid_disc, probs*log_probs, 0)` rõ ràng và independent test gradient invalid logits zero.

**Chưa xong / vì sao:** Legacy masac/learner.py chưa sửa; numeric GPU edge case chưa profiler.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-24 — CANONICAL_AND_LEGACY_CPU_PATCHED
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Active V344 constructor gọi torch.manual_seed toàn cục, phá seed state của caller.

**Code sửa / bằng chứng CPU:** Sửa trực tiếp V344 torch.random.fork_rng(...) giữ seeded deterministic initialization mà không đổi global RNG; 2 RED->GREEN.

**Chưa xong / vì sao:** CUDA selected-device RNG fork path chưa test GPU, CPU caller RNG passed.

**Log chứng minh:** `audit/track2/RED_LEGACY_ACTIVE_HYBRID_CPU.log`, `audit/track2/GREEN_LEGACY_HYBRID_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-25 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy MATD3 và MASAC khác hệ số 0.5 trong twin-Q critic MSE.

**Code sửa / bằng chứng CPU:** Canonical MATD3/MASAC dùng MSE1+MSE2, masked sample denominator chuẩn hóa; 4-mode updates CPU passed.

**Chưa xong / vì sao:** Legacy masac/learner.py giữ historical 0.5 scale để phân biệt baseline cũ.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-26 — PARTIAL_CPU_VERIFIED_OPEN
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy mixed-precision FP16 sync + replay fancy-indexing and state duplicates.

**Code sửa / bằng chứng CPU:** Canonical Track3 GpuRingReplayFP32 T×E time slice, sample FP32, no duplicated flatten state, strict dtype reject; CPU exact memory oracle.

**Chưa xong / vì sao:** Legacy core/replay.py and precision.py không bị xóa/sửa; GPU performance memory real not measured.

**Log chứng minh:** `audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json`, `audit/track3/GREEN_REPLAY_STAGE1_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-27 — PARTIAL_CPU_VERIFIED_OPEN
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy sparse independent critic ngoại lệ online Q khiến backprop N*K.

**Code sửa / bằng chứng CPU:** Canonical MASAC ST-Gumbel vectorized counterfactual N, no K enumeration; test Q input actor teammates correct.

**Chưa xong / vì sao:** Exact `K` enumeration option của đặc tả chưa triển khai, không kết luận parity với BenchMARL exact distribution.

**Log chứng minh:** `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-28 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy alpha_d optimizer Adam cập nhật momentum dù all single-option states.

**Code sửa / bằng chứng CPU:** Canonical BranchlessMaskedAdamFP32 no drift in log_alpha_d,m,v,step after warmed momentum; CPU 4-mode test.

**Chưa xong / vì sao:** VanillaMASAC old path unchanged; CUDA speed/check still pending.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-29 — PARTIAL_CPU_VERIFIED_OPEN
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Legacy train_one_hop_power_v365.py tạo World CPU dù learner GPU, copies .numpy per step.

**Code sửa / bằng chứng CPU:** Track3 mới có WarpOneHopZeroSyncAdapter with device selectable + CPU World real smoke MATD3/MASAC, auto-reset, shared stream prototype.

**Chưa xong / vì sao:** Old trainer V365 remains CPU; new CUDA pipeline never run because Sandbox no NVIDIA driver; no full zero-sync proof.

**Log chứng minh:** `audit/track2/REAL_NEIGHBOR82_matd3_MASKED_OPTIMIZER_CPU_SMOKE.log`, `audit/track2/REAL_NEIGHBOR82_masac_MASKED_OPTIMIZER_CPU_SMOKE.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-30 — CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED
**Phán quyết nguồn**: `ADJUDICATOR_CONFIRMED`.

**Nguyên nhân gốc:** Vanilla MATD3/MASAC chỉ shared actor, lưu one-hot và mask/replay duplicated, không checkpoint optimizer.

**Code sửa / bằng chứng CPU:** Canonical supports shared/independent actor & critic, uint8 replay route, module save/load optimizer, Track3 ring store mask derived.

**Chưa xong / vì sao:** Vanilla original remains limited; exact full-world resume not supported.

**Log chứng minh:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

### T2-31 — REJECTED_NO_CODE_CHANGE
**Phán quyết nguồn**: `REJECTED`.

**Nguyên nhân gốc:** Đề xuất 2B dùng a_replay[-i] cho MASAC independent actor, sai on-policy Q^pi teammates.

**Code sửa / bằng chứng CPU:** Không áp dụng: MASAC teammates=current policy detached, MATD3 teammates=replay, hook Q inputs CPU chứng minh.

**Chưa xong / vì sao:** REJECTED theo adjudicator gốc; kiểm tra là selected tensor inputs, không chứng minh bit-exact TorchRL.

**Log chứng minh:** `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`

**Dòng nguyên bản trong adjudication (giữ trong JSON/CSV)**: `TRACK2_31_STATUS_AFTER_CPU.json` trường `original_adjudication_row_unmodified` hoặc mở `reference_input/track2_adjudicated.md`.

## D. CPU RED→GREEN thực chạy

1. `RED_ALGO_MOMENTUM_FP32_ABI_CPU.log`: **10 FAILED / 2 passed trước sửa**, test dead actor Adam/critic invalid replay/RF cap, không giấu lỗi.
2. `GREEN_STAGE2_ALGO_CPU.log`: **12 passed** sau triển khai ZeroDriftMaskedAdamFP32 và power matching.
3. `RED_LEGACY_ACTIVE_HYBRID_CPU.log`: **2 FAILED** T2-13/24 trong V344; `GREEN_LEGACY_HYBRID_CPU.log`: **25 PASS** gồm original legacy test.
4. `RED_FIXED_HEAD_ENTROPY_CPU.log`: **1 FAILED** fixed rf/head entropy; `GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`: **27 PASS** sau sửa.
5. `RED_CTDE_MATH_ORACLES_CPU.log` tên ban đầu nhưng **9 PASS** ngay test đầu tiên: PyTorch Adam reference, counterfactual actor teammate Q hooks, manually computed joint Bellman entropy, checkpoint optimizer state. Xem log thực, đừng coi file RED là lỗi nếu nội dung là PASS.
6. `FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`: **501 PASSED, 144 subtests PASS**, 0 failed trong **bộ test chọn**, không phải toàn repository.
7. `REAL_NEIGHBOR82_matd3_MASKED_OPTIMIZER_CPU_SMOKE.log` và `...masac...`: Mỗi algo chạy E2, 5 vector steps, 4 learner updates trên **Warp World thật CPU**, không phải Synthetic benchmark.

## E. Lỗ hổng/giới hạn cần làm tiếp để công bố khoa học

- **Không GPU T4** (`nvidia-smi` không có; Torch/Warp CUDA false). CUDA occupancy, kernel race và throughput 2×T4 hoàn toàn **không đo**.
- **ZeroDriftMaskedAdamFP32 thay thế fused Adam** để đảm bảo correctness trên dead actor và invalid replay. Nên benchmark nó trên T4, cân nhắc một CUDA fused masked optimizer nếu tốc độ kém, không được đổi ngược lại unmasked fused Adam và tuyên bố không drift.
- **Không có benchmark official upstream commit-pinned**. BenchMARL/FastTD3/FlashSAC là nguồn thiết kế, code hiện tại là hybrid custom, chưa chính thức tương đương bitwise.
- **Không có exact K-enumeration Hybrid SAC option**, chỉ có ST-Gumbel vectorized; cần ablation estimator bias.
- **Old `scripts/gpu/train_one_hop_power_v365.py` vẫn dùng legacy HybridMATD3V344, CPU**; Track3 new runner mới sử dụng canonical; tránh nhầm hai trainer.
- **Legacy original core/matd3/masac/vanilla** được giữ nguyên để tái hiện paper baseline cũ, không gắn nhãn “đã sửa tất cả”, kể cả phần FP16 và optimizer.
- **Replay 1M Track3 & GPU optimizer** chưa thật sự alloc trên CUDA; VRAM là estimate layout, boundary cap F32768 phải theo dõi invalid mask; checkpoint model-only chưa exact training resume.
- **Held-out learned-policy PDR cuối episode** chưa có; controlled stationary PDR (24/24) không chứng minh policy PDR.
- **Một lỗi legacy ngoài Track2**: V386 UQ8.8 eta0 broad suite đã từng FAIL, track2 selected suite PASS không biến full repo thành PASS.

## F. Tái hiện

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
python -m pytest -q tests/test_v395_track2_*.py baselines_clean/test_baselines_and_replay.py
python -m audit.track3.t4_fp32_memory_preflight_v395
python -m baselines_clean.fast_train_eval_2xt4 --mode single_gpu --device cpu --use-warp-world --algo matd3 --num-envs 2 --replay-steps-per-env 8 --batch-size 4 --outer-steps 5 --warmup-outer-steps 2 --horizon 20 --eval-interval 0 --eval-envs 0
```

## G. Nguồn chuẩn & giới hạn trích dẫn

- Original adjudication user source: `audit/track2/reference_input/track2_adjudicated.md`, không tự sửa phán quyết 2A/2B/2C.
- BenchMARL `https://github.com/facebookresearch/BenchMARL` (MADDPG/MASAC model), FastTD3 `https://github.com/younggyoseo/FastTD3` (policy smoothing/GPU replay/multi-seed), FlashSAC `https://github.com/Holiday-Robot/FlashSAC` (GPU off-policy implementations). Các repo thay đổi theo thời gian, bản này không pin upstream commit nên ghi là concept reference, **không nói exact source parity**.

## H. Quy trình SELF-REVIEW

Nguồn, 31 status JSON, tất cả code diff, RED/GREEN tests, CPU smoke, regression và ZIP verification được người thực hiện tự soát. Không gọi subagent/independent reviewer; không báo PASS khi CUDA không có.
