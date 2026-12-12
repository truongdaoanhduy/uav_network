# V399 — Báo Cáo Tổng Hợp & Gói Sửa Lỗi Toàn Diện (Anti-Saturation Tanh + Q1-Grade Baselines + Sửa Lỗi Kernel/Learner + Xác Minh Đa Tác Tử)

> **TÀI LIỆU LỊCH SỬ V399 (KHÔNG PHẢI FLOW ACTIVE):** Các benchmark 4 thuật toán và lệnh FastMATD3-SimbaV2 / FlashMASAC-Distributional bên dưới là evidence trước ngày 12/12/2026. Nhánh hiện hành chỉ còn MATD3 và MASAC. **Không dùng các lệnh accelerated của tài liệu này để chạy trên main mới.** Xem [`docs/MATD3_MASAC_ONLY_V399R1_VI.md`](docs/MATD3_MASAC_ONLY_V399R1_VI.md). Source đầy đủ trước khi xóa vẫn ở `backup/before-matd3-masac-only-20261212`.


- **Nền tảng gốc**: V398 (`V398_MATD3_METHOD_TRIALS_FULL_SOURCE_20261212.zip`)
- **Ràng buộc cốt lõi được giữ nguyên 100%**:
  - **Mô hình bài toán**: Zhang et al. (2024) làm gốc + vùng mất sóng (blackout zone) của Xue et al. (2026) + mạng không dây IEEE 802.11 CSMA/CA từ [UavNetSim-v1](https://github.com/Zihao-Felix-Zhou/UavNetSim-v1).
  - **Độ chính xác số học**: Strict IEEE-754 **FP32** (`allow_tf32=False`, không dùng `fp16`/`bf16`/`autocast`/`GradScaler`).
  - **Hiệu năng GPU**: Zero-sync hot loop (`act()` / `update()` / CUDA `step()` không có `.item()`, `.cpu()`, `Tensor.__bool__`, `cuda.synchronize()`), mục tiêu Kaggle **2× Tesla T4** (`num_envs=1024`, `replay=1,000,000`, `batch_size=2048`, VRAM ring replay = `2.187 GiB`).
  - **Tương thích ngược**: Toàn bộ giá trị mặc định `preset="vanilla"` của 4 thuật toán (`CanonicalMATD3FP32`, `CanonicalMASACFP32`, `FastMATD3SimbaV2FP32`, `FlashMASACDistFP32`) được bảo toàn 100% cho các bộ test cũ (`test_baselines_and_replay.py`, `test_unified_e2e_v395.py`).

---

## 1. Kết Luận Nguyên Nhân Gốc Rễ Bão Hòa Tanh (Adjudicated Root-Cause Ranking)

Sau kiểm toán độc lập bởi 2 cặp tác tử + 1 Trọng tài thứ 3 (xem chi tiết tại `audit_reports/adjudicated_pair1_tanh.md`):

1. **Nguyên nhân chính (Mô hình / Thuật toán / Optimizer)**:
   - `MATD3` tiền định (deterministic) không có lực kéo ngược nội tại (entropy term $\alpha = 0$); chuẩn trọng số trunk/head không bị chặn kết hợp với tính bất biến tỉ lệ của Adam (`1/√v̂`) khiến pre-tanh logits bão hòa ngay cả khi critic ngẫu nhiên bị đóng băng (`61.70%` `sat99` ở V397; `75.00%` `sat99` sau 300 cập nhật trên 512 transition thực trong V399).
   - Ở `CanonicalMATD3FP32`, thêm **LayerNorm** là yếu tố ổn định đơn lẻ mạnh nhất theo chuẩn các bài báo Q1/A* (giảm `sat99` từ `85.60%` xuống `27.03%` ở 1k bước V398, và khi kết hợp trong preset `q1_layernorm` với ObsNorm + ReturnNorm + small head init + deadzone pre-tanh L2 `1e-3` đạt **`0.00%` `sat99`** ở stress test thực tế V399).
   - Ở `FastMATD3SimbaV2FP32`, nguyên nhân bão hòa tại 10k cập nhật CUDA (`51.4648%` `sat99` ở V398) là lớp đầu ra `SimbaV2Actor.head` nằm ngoài phép chiếu siêu cầu (hyperspherical projection) của SimbaV2 (`head_norm = 15.32`, `max(||w||_2 + |b|) = 9.53`). Phép chiếu có xét bias `||w_k||_2 + |b_k| <= 2.5` (`actor_head_bound_max=2.5`) trên các chiều liên tục `[:cont_dim]` là cơ chế duy nhất đạt **`0.00000%` `sat99`** xuyên suốt 10k cập nhật CUDA mà vẫn giữ nguyên `argmax` tuyến tính cho kênh rời rạc.
2. **Nguyên nhân khuếch đại định hướng (Hình học kịch bản & Phần thưởng)**:
   - Tỉ lệ phần thưởng nhận thức/an toàn của Zhang lớn hơn `10^2–10^5×` so với phạt năng lượng RF, đẩy các kênh RF lên `84–86%` `sat99` ở 10k bước; phép chiếu hình tròn đơn vị XY có vùng chết gradient hướng tâm ngoài `||a_xy||_2 = 1`.
3. **Nguyên nhân tăng tốc thứ cấp (Phân phối đầu vào / Phần thưởng)**:
   - Dữ liệu replay Warp thực tế (`512` transitions, `0` NaN/Inf) có trung bình `obs = +0.5268` (gồm 21–24 chiều hằng số `+1.0` từ các slot vật cản trống) và `reward` trải rộng `[-200.15, +1312.27]` (`std = 169.18`).
4. **Nguyên nhân sai lệch lặp lại cùng seed trên GPU Online (`-6,891` vs `-17,828`)**:
   - Thiếu cờ CUDA tất định trong `configure_strict_fp32()` VÀ phép `scatter_add_` (`atomicAdd` không tất định trên CUDA) bên trong `c51_categorical_projection()` ở cả **`fast_matd3_simbav2_fp32.py`** lẫn **`flash_masac_dist_fp32.py`**. Đã khắc phục bằng cờ `--deterministic` + hàm `c51_categorical_projection_deterministic` (dùng `F.one_hot` + `torch.bmm` phân đoạn).

---

## 2. Phân Loại Chính Xác 264 Lỗi CPU Còn Lại & Trạng Thái CUDA World

Xem chi tiết tại `audit_reports/adjudicated_pair2_code.md`:

- **CUDA World (`step_v67_masked`)**: 12/13 module Warp non-MAC biên dịch CUDA thành công (`0.16s–20.15s`). Riêng `step_v67_masked` (`mission_v79_reset_obs.py:21-30`) sinh file `.cu` 27.487 dòng truyền struct 185 trường (~10.4 KB) `@wp.struct NetworkBuffersV67` theo giá trị (by-value) 119 lần → `.sm86.ptx` phình lên **57.65 MB**, vượt ngưỡng JIT 600s. Đây là giới hạn kiến trúc kernel Warp ngoài phạm vi vá cục bộ; cấu hình sản xuất chuẩn là **CPU World + CUDA Learner**.
- **264 phần tử fail CPU cũ (`259` test duy nhất)**:
  - **3 phần tử (1.1%) — 2 lỗi code thực sự**: **ĐÃ SỬA 100%** (`S2-01` P0 tại `event_finish_v383.py:222-232` và `S2-02` P1 tại `events_v67.py:91-99`).
  - **177 phần tử (67.0%)**: Hợp đồng test kế thừa (legacy V60–V386: khóa SHA cũ, ABI kernel cũ, hành vi đã được thay thế có chủ đích bởi V383–V398).
  - **84 phần tử (31.8%)**: Phụ thuộc phần cứng/bên ngoài (`requires_cuda`: 39, `upstream_checkout_metadata`: 33, `external_evidence_missing`: 9, `historical_git_object_unavailable`: 3).

---

## 3. Danh Sách Các Tệp Đã Sửa / Bổ Sung Trong V399

| Tệp | Nội dung sửa / nâng cấp |
|---|---|
| `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py` | **S2-01 (P0)**: Bổ sung `one_hop_guard_active` bảo vệ cơ chế 1-hop V365 mà vẫn giữ nguyên chuyển tiếp đa chặng DSDV (D4-06) và ABI `SimDimsV67`. |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` | **S2-02 (P1)**: Khôi phục `same_owner = s.frozen[e, r] != wp.uint8(0)` cho nhánh `route_mode != 2`, giữ nguyên 100% nhánh sản xuất `route_mode == 2`. |
| `pyproject.toml` | **S2-06 (P2)**: Thêm `pythonpath = [".", "research/zhang_xue/src"]` cho `[tool.pytest.ini_options]`. |
| `baselines_clean/matd3_benchmarl_fp32.py` | Thêm `preset="vanilla" \| "q1_layernorm"`, `_BatchedLayerNormFP32`, `EmpiricalObsNormalizerFP32`, `ReturnScaledRewardNormalizerFP32`, `small_head_init`, **S2-03** (`share_critic=False` không ghép chéo loss giữa các agent), **S2-04** (`_pending_critic_mask` tích lũy qua `policy_delay`), sửa lỗi trọng số `pre_tanh_l2_weight` theo từng agent + `pre_tanh_deadzone_tau`, `critic_warmup_updates`, telemetry zero-sync và checkpoint đầy đủ. |
| `baselines_clean/masac_benchmarl_fp32.py` | Thêm `preset="vanilla" \| "q1_layernorm"`, `_BatchedLayerNormFP32`, obs/reward norm, `small_head_init`, **S2-03**, `critic_warmup_updates`, telemetry zero-sync và checkpoint đầy đủ. |
| `baselines_clean/zero_drift_distributional_fp32.py` | Thêm `project_active_cont_head_` (hỗ trợ cả `nn.Linear` dùng chung và đầu ra batch 3D `(K, H, out)` với bảo vệ zero-drift cho agent chết) và `c51_categorical_projection_deterministic` (không dùng `scatter_add_`). |
| `baselines_clean/fast_matd3_simbav2_fp32.py` | Thêm `preset="vanilla" \| "v399_stable"`, `actor_head_bound_max=2.5` + `head_bound_activation_count`, `critic_warmup_updates` (đóng băng làm nguội `gumbel_tau` trong warmup), **S2-03**, **S2-04**, `deterministic_c51`, telemetry zero-sync và checkpoint đầy đủ. |
| `baselines_clean/flash_masac_dist_fp32.py` | Thêm **S2-03**, `deterministic_c51`, `critic_warmup_updates`, telemetry zero-sync và checkpoint đầy đủ. |
| `baselines_clean/unified_e2e_train_eval_2xt4.py` | Thêm **S2-05** (bỏ qua ~99.9% lệnh `_read_obs()` dư thừa trên CPU World bằng `if self.device.type == "cuda" or bool(done.detach().numpy().any()):`), cờ CLI `--deterministic`, `--q1-preset`, `--use-layer-norm`, `--actor-head-bound-max`, `--critic-warmup-updates`, và sửa lỗi `build_agent` truyền `pre_tanh_l2_weight` & `num_envs`. |
| `baselines_clean/test_v399_antisat_and_fixes.py` | Bộ 14 bài kiểm thử chuyên biệt cho toàn bộ sửa lỗi V399, anti-saturation, deterministic C51, zero-drift, S2-01..S2-05 và checkpoint backward-compatibility. |

---

## 4. Kết Quả Kiểm Thử & Benchmark Thực Tế (CPU Sandbox, Strict FP32)

> **Lưu ý minh bạch phần cứng**: Sandbox xác minh là môi trường **CPU-only** (không có GPU CUDA vật lý). Toàn bộ 164 test CPU và benchmark chống bão hòa thực tế chạy hoàn toàn bằng FP32 trên CPU với `torch.use_deterministic_algorithms(True)`; kiểm thử CUDA thực tế trên Kaggle **2× Tesla T4** dùng đúng các lệnh bên dưới.

### 4.1. Tổng Hợp Kiểm Thử Tự Động (**164 passed, 0 failed**)
- `py_compile` (17 file): **17/17 PASS**
- `baselines_clean/test_baselines_and_replay.py`: **5/5 PASS** (VRAM estimator = `2.1870 GiB`)
- `baselines_clean/test_unified_e2e_v395.py`: **31/31 PASS**
- `baselines_clean/test_v399_antisat_and_fixes.py`: **14/14 PASS**
- `tests/test_v395_*.py -k "not cuda"`: **95/95 PASS** (1 deselected `cuda`)
- `tests/test_v365_optional_one_hop_power.py tests/test_v93_simultaneous_mac.py -k "not cuda"`: **19/19 PASS** (4 deselected `cuda`)

### 4.2. Benchmark Chống Bão Hòa & Tất Định Bitwise (300 Critic Updates, 512 Real Warp Transitions, Seed 44)

| Cấu hình | `sat95` | `sat99` | `max\|z\|` | `mean(1 - tanh²z)` | NaN/Inf | Bitwise Determinism |
|---|---:|---:|---:|---:|---:|---|
| `CanonicalMATD3FP32(preset="vanilla")` | 75.10% | 75.00% | 11.1030 | 0.1657 | 0 | PASS (`0.0e+00`) |
| `CanonicalMATD3FP32(preset="q1_layernorm")` | 52.32% | **0.00%** | 2.4776 | 0.2644 | 0 | PASS (`0.0e+00`) |
| `FastMATD3SimbaV2FP32(preset="v399_stable")` | **0.00%** | **0.00%** | 0.5833 | **0.8847** | 0 | PASS (`0.0e+00`) |
| `CanonicalMASACFP32(preset="q1_layernorm")` | **0.00%** | **0.00%** | 0.1237 | **0.9990** | 0 | PASS (`0.0e+00`) |
| `FlashMASACDistFP32(deterministic_c51=True)` | **0.00%** | **0.00%** | 0.2827 | **0.9953** | 0 | PASS (`0.0e+00`) |

---

## 5. Lệnh Chạy Chuẩn (Kaggle 2×T4 / Clore GPU / CPU Local)

### Áp dụng gói vá vào repo V398
Giải nén file `.zip` này đè lên thư mục gốc của repo V398 (mọi đường dẫn tương đối `baselines_clean/...`, `research/...`, `pyproject.toml` khớp 1-1).

### 1. Chạy lại toàn bộ test xác minh trên CPU
```bash
PYTHONPATH=.:research/zhang_xue/src python3 baselines_clean/test_baselines_and_replay.py
PYTHONPATH=.:research/zhang_xue/src pytest -q \
  baselines_clean/test_v399_antisat_and_fixes.py \
  baselines_clean/test_unified_e2e_v395.py \
  tests/test_v365_optional_one_hop_power.py \
  tests/test_v93_simultaneous_mac.py \
  tests/test_v395_*.py -k "not cuda"
```

### 2. Huấn luyện trên Kaggle 2×T4 (CPU World + CUDA Learner, Strict FP32, Deterministic)
- **MATD3 Q1-Baseline (`q1_layernorm` — LayerNorm + ObsNorm + ReturnNorm + Pre-Tanh L2 + Critic Warmup)**:
```bash
PYTHONPATH=.:research/zhang_xue/src python3 baselines_clean/unified_e2e_train_eval_2xt4.py \
  --algo matd3 --q1-preset q1_layernorm --deterministic \
  --world-device cpu --learner-device cuda:0 \
  --num-envs 1024 --replay-capacity 1000000 --batch-size 2048 --seed 44
```
- **MASAC Q1-Baseline (`q1_layernorm`)**:
```bash
PYTHONPATH=.:research/zhang_xue/src python3 baselines_clean/unified_e2e_train_eval_2xt4.py \
  --algo masac --q1-preset q1_layernorm --deterministic \
  --world-device cpu --learner-device cuda:0 \
  --num-envs 1024 --replay-capacity 1000000 --batch-size 2048 --seed 44
```
- **FastMATD3-SimbaV2 Production Stable (`v399_stable` — `actor_head_bound_max=2.5` + `deterministic_c51` + `critic_warmup_updates`)**:
```bash
PYTHONPATH=.:research/zhang_xue/src python3 baselines_clean/unified_e2e_train_eval_2xt4.py \
  --algo fast_matd3_simbav2 --q1-preset v399_stable --deterministic \
  --world-device cpu --learner-device cuda:0 \
  --num-envs 1024 --replay-capacity 1000000 --batch-size 2048 --seed 44
```
- **FlashMASAC-Distributional (Strict FP32 + Deterministic C51)**:
```bash
PYTHONPATH=.:research/zhang_xue/src python3 baselines_clean/unified_e2e_train_eval_2xt4.py \
  --algo flash_masac_dist --deterministic \
  --world-device cpu --learner-device cuda:0 \
  --num-envs 1024 --replay-capacity 1000000 --batch-size 2048 --seed 44
```
- **Chạy song song 2 seed trên Kaggle 2×T4** (GPU 0 chạy seed 44, GPU 1 chạy seed 45 để tối đa hóa thông lượng mà không tốn băng thông PCIe):
```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:research/zhang_xue/src python3 baselines_clean/unified_e2e_train_eval_2xt4.py --algo fast_matd3_simbav2 --q1-preset v399_stable --deterministic --world-device cpu --learner-device cuda:0 --num-envs 1024 --replay-capacity 1000000 --batch-size 2048 --seed 44 &
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=.:research/zhang_xue/src python3 baselines_clean/unified_e2e_train_eval_2xt4.py --algo matd3 --q1-preset q1_layernorm --deterministic --world-device cpu --learner-device cuda:0 --num-envs 1024 --replay-capacity 1000000 --batch-size 2048 --seed 44 &
wait
```

---

## 6. Cơ Sở Học Thuật Q1/A* (20 Bài Báo Được Xác Minh)

Xem toàn văn phân tích & ánh xạ mã nguồn tại `audit_reports/adjudicated_pair3_design.md`:
- **LayerNorm trong Actor/Critic Off-Policy Baselines**: Bjorck et al. (ICLR 2022), RLPD (Ball et al., ICML 2023), CrossQ (Bhatt et al., ICLR 2024 Spotlight), Nauman et al. (ICML 2024), BRO (Nauman et al., NeurIPS 2024 Spotlight), Lyle et al. NaP (NeurIPS 2024).
- **Chống Bão Hòa Tanh / Chặn Biến Độ Đầu Ra**: SimBa (Lee et al., ICLR 2025 Spotlight), SimbaV2 (Lee et al., ICML 2025 Spotlight), FlashSAC (RSS 2026), Andrychowicz et al. (ICLR 2021), SOP (Wang et al., ICML 2020).
- **Chuẩn MARL & Distributional Critic**: BenchMARL & HARL (JMLR 2024), C51 (Bellemare et al., ICML 2017), HL-Gauss (Farebrother et al., ICML 2024), FastTD3 (`younggyoseo/FastTD3`).
