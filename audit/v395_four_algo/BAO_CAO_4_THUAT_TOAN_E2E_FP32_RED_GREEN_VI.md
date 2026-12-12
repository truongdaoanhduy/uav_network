# Kiểm toán V395 — Bốn thuật toán strict-FP32 và luồng huấn luyện Neighbor82 end-to-end (CPU first)

**Phiên bản/nền:** V395 six-limits đã nghiệm thu CPU `44f9bde3800a2139d3330d0517b49d3cf63f0978`. Mọi thay đổi mới nằm trên nhánh worktree riêng `audit/v395-four-algorithm-e2e-cpu-20261211`. Mô phỏng thực tế **Neighbor82**, application chọn hop, **không vận hành DSDV**. `PyTorch 2.7.1+cu126`, `Warp 1.18.0` trên CPU Sandbox; **không có CUDA driver, chưa đụng Clore/Kaggle/GitHub push**.

## Kết luận vắn tắt theo phạm vi *chỉ 4 thuật toán + pipeline*

| Mục | Lỗi thật / nguyên nhân gốc | Thử sửa và bằng chứng | Chốt tình trạng |
|---|---|---|---|
| `matd3` — CanonicalMATD3FP32 | Critic chỉ dùng mask `valid_sample` nên vẫn cập nhật khi tất cả UAV chết, vẫn làm thay đổi critic UAV chết trong independent CTDE. | Mask theo `alive & valid_sample` cả MSE và `ZeroDriftMaskedAdamFP32`, target Polyak dùng mask đúng. RED canonical 6 FAILED tổng cho 2 thuật toán → GREEN 26 PASS mới. World real 6 learner updates. | **CPU sửa thành công**; chưa chứng minh upstream BenchMARL source parity / GPU. |
| `masac` — CanonicalMASACFP32 | Tương tự, critic shared và independent dùng replay validity mà không dùng `alive`, dẫn đến critic học dữ liệu UAV đã chết. | Chuyển weighted MSE và step-mask sang sample `valid_agent`, giữ alpha zero-drift đã có. 4 thuật toán có kiểm tra `Tensor.__bool__/item` không xảy ra trong learner update CPU. | **CPU sửa thành công**; `radial_disk` là project extension, chưa chứng minh paper MASAC tương đương. |
| `fast_matd3_simbav2` | `torch.optim.Adam` chưa masked nên momentum đổi trọng số mặc dù loss=0, normalizer HyperDense và Polyak cũng cập nhật UAV đã chết; critic CE chưa mask `alive`. | `ZeroDriftMaskedAdamFP32`, masked C51 CE, weight normalize chỉ agent active, target Polyak masked. RED 7 FAILED tổng với Flash/normalizer → GREEN; real World6 updates, real split resume trùng trên state có nghĩa. | **CPU sửa thành công**. Không tuyên bố SimbaV2/FastTD3 Q1 đã chứng minh MARL này nhanh/hội tụ cao. |
| `flash_masac_dist` | Cùng lỗi drift, thêm critic là 2 nhánh twin `(2)` hay `(2*N)` và mask trước đó không phản ánh cấu trúc này; actor/critic optimizer có thể drift do momentum. | Mask critic đúng K=2/2N, mask alpha theo quy tắc V395, CE, active-only unit norm/target. CPU Warp real `c51` **và** `hl_gauss` đều đã chạy. | **CPU sửa thành công**. Chưa có CUDA/T4 throughput & empirical learning curve. |
| Reward normalizer `normalization_fp32.py` | V395 dùng `G_t=γ(1-done)G_{t-1}+r_t`; tại terminal, *phần thưởng terminal ở lại trong G_t*, làm sai thông số của episode sau. | Sau `transition_return=γG_{t-1}+r_t`, dùng giá trị này ghi stats, **sau đó** `G_t=where(done,0,transition_return)`. Oracle V395 gốc đổi theo đúng semantics. | **CPU sửa thành công**; checkpoint cũ chứa stats theo định nghĩa trước khác nên không nên dùng để so sánh exact training. |
| Runner/replay | Lệnh Kaggle trong bản V395 dùng `--replay-capacity 1000000` nhưng CLI **không định nghĩa** nên `argparse` từ chối. | Thêm alias chuyển qua `ceil(capacity/num_envs)`; E1024/T977 = **1,000,448** physical transitions. RED argparse reject → GREEN subprocess CLI test. | **CPU sửa thành công phần CLI**, không suy luận 1M replay đã được cấp phát trên T4. |

**Không có lỗi nào của paper bị kết luận sai vì một test V395.** V395 sửa code *kết hợp của dự án*; không tự nhận parity bitwise với upstream BenchMARL/FastTD3/FlashSAC. Không dùng các cụm từ `4 thuật toán đã chứng minh tăng hội tụ` khi **chưa có experiment đủ horizon, seeds, CI/IQM**.

## Nguyên nhân gốc và minh chứng RED → GREEN

### A. Momentum drift trên replay invalid và UAV chết (4 thuật toán)

Khi Adam từng có `m≠0`, gradient zero ở bước sau **không giữ** tham số bất biến: moment theo beta vẫn dịch chuyển tham số; thứ tự `Adam.step()` → `HyperDense.normalize_parameters()` càng khiến weight thay đổi. Các target `τθ + (1−τ)θ'` cũng không được update cho agents không hợp lệ. `valid_mask` của replay (đặc biệt khi boundary overflow) không tương đương alive: một row hợp lệ có thể chứa UAV chết.

Trước sửa: `audit/v395_four_algo/evidence/RED_DISTRIBUTIONAL_ZERO_DRIFT_REWARD_RESET_CPU.log` = **7 FAILED** (2 distributional × shared/independent + 2 all dead + 1 reward); `audit/v395_four_algo/evidence/RED_CANONICAL_ALL_DEAD_CRITIC_MASK_CPU.log` = **6 FAILED** (MATD3/MASAC shared + independent + partial-dead critic). Hai bộ RED được chạy **trước khi** sửa từng nhóm theo thứ tự.

Sau sửa: `baselines_clean/zero_drift_distributional_fp32.py` cung cấp active-slice layer hypersphere normalize và masked target Polyak, dựa trên `zero_drift_adam_fp32.py` của Track2; critic C51/HL-Gauss và MSE lấy loss trên `valid_agent` hoặc `valid_world` để có đúng denominator. Không chọn optimizer bằng `__class__.__name__` khi init, vì Flash critic **twin ensemble K=2/2N**; cả mixed share modes đều test. `audit/v395_four_algo/evidence/FINAL_NEW_DEEP_CONTRACTS_STRICT_FP32_ZERO_SYNC_CPU.log` = **26 PASS** (zero-state drift, optimizer moment/step, partial-dead, mixed share, host bool conversion, CLI).

**Rủi ro performance:** `ZeroDriftMaskedAdamFP32` là un-fused correctness path, lặp tensors bằng Python và dùng `torch.where`/bias correction trên GPU. Chưa đo CUDA throughput; có thể chậm hơn `Adam(fused=True)` trước đó. Cần benchmark thực T4 trước khi khẳng định Fast/Flash.

### B. Sai ranh giới reward normalizer

Phiên bản V395 cũ test oracle theo cùng công thức sai, khiến test cũ PASS nhưng không phát hiện rò terminal reward sang return episode sau. Oracle mới thử episode reward `2,5 terminal,3`: thống kê quan sát episode cuối = `0.9*2+5=6.8`, accumulator reset về zero sau terminal, reward episode sau return=3. Test giữ strict FP32 và state_dict. Kết quả trong `GREEN_STAGE1_FOUR_ALGO_ZERO_DRIFT_REWARD_CPU.log` (7 PASS) và final 26 PASS.

### C. Runner 2×T4 cho yêu cầu replay 1 triệu

Đầu vào Kaggle từng được quảng cáo:

```bash
python3 baselines_clean/unified_e2e_train_eval_2xt4.py --algo flash_masac_dist --num-envs 1024 --replay-capacity 1000000 --batch-size 2048
```

Trước sửa: `RED_RUNNER_REPLAY_CAPACITY_REJECTED.log`, `error: unrecognized arguments: --replay-capacity 1000000`. Sau sửa: `GREEN_RUNNER_REPLAY_CAPACITY_ALIAS_CPU.log`, subprocess smoke PASS. Runner mặc định `--mode dual_seed` muốn **hai GPU thật**, **không thể chạy** dual-seed trên Sandbox CPU. Replay capacity là số slots **được cấp phát** (ceiling), không phải số unique transitions đã điền hoặc đảm bảo 100% sampling hợp lệ khi T3-LIMIT-05 overflow.

## Kết quả thực nghiệm đã chạy (không dùng synthetic World)

Tất cả 4 thuật toán: seed 44, Warp Neighbor82 CPU thực, E=2, H=12, outer-steps=8, warmup=2, batch=4, UTD=1, replay T20, **6 learner updates mỗi thuật toán**. Evaluation E=1 H=12; metric terminal đọc không auto-reset trước PDR. Chạy **tuần tự**.

| Thuật toán | Kết quả CPU E2 | PDR hợp lệ ở episode test | Bằng chứng |
|---|---|---|---|
| MATD3 | 6 updates, 16 env-steps, không crash | `None` (GCS-offered=0) | `evidence/REAL_NEIGHBOR82_matd3_E2_B4_T12_8STEPS_CPU.log` |
| MASAC | 6 updates, 16 env-steps, không crash | `None` (GCS-offered=0) | `evidence/REAL_NEIGHBOR82_masac_E2_B4_T12_8STEPS_CPU.log` |
| FastMATD3-SimbaV2 | 6 updates, 16 env-steps, không crash | `None` (GCS-offered=0) | `evidence/REAL_NEIGHBOR82_fast_matd3_simbav2_E2_B4_T12_8STEPS_CPU.log` |
| FlashMASACDist (C51) | 6 updates, 16 env-steps, không crash | 20/20 GCS packets, matured=100% *cho episode này* | `evidence/REAL_NEIGHBOR82_flash_masac_dist_E2_B4_T12_8STEPS_CPU.log` |
| FlashMASACDist (HL-Gauss) | Real Warp E2 smoke PASS | 20/20 GCS packets, matured=100% *cho episode này* | `evidence/REAL_NEIGHBOR82_FLASH_HL_GAUSS_E2_B4_8_STEPS_CPU.log` |

**Không thể dùng 20/20 để chọn Flash:** các agent gần như chưa học, không có kiểm định ý nghĩa thống kê, không cùng chính sách/action sequence; mô phỏng chọn next-hop và GCS theo learning, 0 packets có denominator PDR không xác định, **không có 0% PDR được bịa**. `eval_collision_rate` ở V395 đã được ghi scope chỉ là geometry-risk flags, không phải impact rate thực. Blackout AoI khác GCS AoI, đã chỉ ra ở báo cáo T3-LIMIT-04 trước.

### Test resume thật cho cả 4 (vượt kiểm tra synthetic)

`audit/v395_four_algo/VERIFY_REAL_NEIGHBOR82_FOUR_RESUMES_CPU.py` chạy từng thuật toán **liền 8 bước** vs **4 bước → checkpoint → resume 4 bước** trên **World Neighbor82 thật**, so sánh byte/Tensor các trường `agent_state`, **optimizer**, `env_state` (World Warp arrays), `obs`, `rng_states` và **replay transitions đã ghi cùng slots boundary còn có nghĩa**. `audit/v395_four_algo/evidence/REAL_FOUR_ALGO_BIT_EXACT_WORLD_FULL_SESSION_CPU.log`: **4/4 PASS**; machine JSON `REAL_FULL_SESSION_ALL_FOUR_BITEXACT_CPU_SUMMARY.json`.

Lần thử đầu so sánh toàn bộ `replay_state` sai vì `torch.empty` tạo các ô chưa ghi có bytes tùy ý (uninitialized); phép so sánh chứng minh đúng phải **bỏ qua ô chưa có transition**; script lưu đúng cách ở final. Không khẳng định raw checkpoint whole-file SHA bằng nhau hoặc all-byte-identical trên GPU.

## Full CPU regression, không phóng đại tổng

- `audit/v395_four_algo/evidence/FINAL_FOUR_ALGO_FULL_SELECTED_PYTEST_CPU.log` **125 passed**: V395 track1–3, 6-limit new, 26 new deep contracts, V386 và V395 unified original 31. Có chồng lấn nếu chạy lẻ, không cộng các số.
- `audit/v395_four_algo/evidence/FINAL_FOUR_ALGO_BASELINE_REPLAY_CONTRACT_CPU.log` **5/5 groups passed**, gồm strict-FP32 & ring replay cases.
- `audit/v395_four_algo/evidence/GREEN_TRACK2_TRACK3_REGRESSION_CPU.log`: **42 passed** (subset trong tổng 125).
- `audit/v395_four_algo/evidence/AST_ALL_PYTHON_V395_FOUR_ALGO_CPU.log`: **1385 Python AST parse PASS**, không phải C++/Warp CUDA compile test.
- Không chạy full repository `pytest` nhiều nghìn trường hợp; chưa có bằng chứng toàn bộ repository pass.

## Paper/upstream: Điều gì có và không có chứng cứ?

- **BenchMARL MASAC** dùng `SACLoss/DiscreteSACLoss` của TorchRL; `CanonicalMASACFP32` này là hybrid CTDE mã tùy chỉnh, chưa có parity end-to-end với pinned upstream commit. https://github.com/facebookresearch/BenchMARL/blob/main/benchmarl/algorithms/masac.py
- **FastTD3** chính thức mô tả parallel simulation, large-batch, distributional critic; repository có tùy chọn SimbaV2. **Không có phép chạy baseline Q1 ở UAV scenario này chứng minh FastMATD3-SimbaV2 vượt MATD3**. https://github.com/younggyoseo/FastTD3
- **SimbaV2**: Lee và cộng sự, *Hyperspherical Normalization for Scalable Deep Reinforcement Learning*, ICML 2025. Đây là architectural idea, không phải paper chứng minh phiên bản multiagent Neighbor82 này. https://proceedings.mlr.press/v267/lee25u.html
- **FlashSAC** robot-control chính thức: FlashSAC high-dimensional robot RL, source https://github.com/dohyeonkim-ctrl/FlashSAC . `FlashMASACDistFP32` hybrid multiagent 8-way network action C51/HL-Gauss **là biến thể dự án**, không phải official FlashSAC source parity / tốc độ benchmark.
- `HL-Gauss` trong code dùng scalar soft-Bellman target để sinh target bin Gaussian-smoothed — đây là xấp xỉ theo thiết kế, không cùng phép chiếu categorical full-distribution C51. Phải so sánh bài toán và seeds trước khi chọn target.

## Các điểm mở cố tình không đánh dấu DONE

1. **T4 strict-FP32 execution chưa chạy:** Warp CUDA kernels, 2×T4 16GiB, 1M replay, batch2048, host sync và optimizer unfused performance chưa đo. **Có thể OOM/biên dịch không hợp lệ**.
2. **Hội tụ và hiệu quả Q1:** Chưa có ≥3–5 seeds tương đương, train horizon/episodes đủ, bootstrap IQM/CI, PDR/AoI/coverage/energy đúng cohort cuối, ablation C51 vs HL-Gauss, throughput và infer cost; không công nhận `Fast/Flash` cao hơn.
3. **Replay boundary overflow:** T3-LIMIT-05 chỉ có telemetry và valid_mask, chưa có bảo đảm lossless dưới mọi biên F, không thay đổi trong phạm vi này.
4. **Checkpoint migration:** Optimizer `torch.optim.Adam` cũ không có per-agent `step` tensor; full checkpoint mới từ branch này **không tương thích bit-exact ngược** nếu cố khôi phục state Adam cũ. Fail-closed là đúng; cần một migration utility có chứng cứ nếu muốn dùng checkpoint cũ.
5. **Thời gian dài và precision:** Micro CPU 8-step test không đại diện GPU T4, không đánh giá chuyển tiếp 1,000 step hay mẫu underflow FP32 ở extreme input. Domain parity UavNetSim và GCS AoI đầy đủ vẫn theo các audit mở đã ghi trước.
6. **Các phiên bản chính thống:** Không tuyên bố thuật toán trong `baselines_clean/` là bản sao chính xác BenchMARL, FastTD3 hay FlashSAC khi chưa chạy per-operation upstream code oracles.

## Lệnh kiểm tra lại trên Sandbox CPU

```bash
export PYTHONPATH=.:research/zhang_xue/src
python -m pytest -q tests/test_v395_four_algo_deep_contracts.py
python -m pytest -q tests/test_v395_*.py tests/test_v386_w5_uq88_count_reward.py baselines_clean/test_unified_e2e_v395.py
python baselines_clean/test_baselines_and_replay.py
python audit/v395_four_algo/RUN_REAL_NEIGHBOR82_FOUR_ALGO_CPU_SMOKES.py
python audit/v395_four_algo/VERIFY_REAL_NEIGHBOR82_FOUR_RESUMES_CPU.py
```

Môi trường `requirements.txt` pin CUDA wheel và Warp x86_64; trên CPU-only có thể dùng `requirements/cpu.txt`. Không có bất kỳ test CUDA nào đã được thực hiện ở đây. Giữ đúng Neighbor82. Lệnh Kaggle gợi ý chỉ chạy sau khi review GPU preflight & tài nguyên, sử dụng `--mode dual_seed --seed 44 --seed2 45` và số bước đủ đào tạo; default 200 outer steps không đạt horizon=1000.
