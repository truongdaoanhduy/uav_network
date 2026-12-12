# Nhật ký Vòng lặp Kiểm chứng Độc lập & Sửa lỗi (Group 3 — `work_v394_v3`)

**Môi trường kiểm chứng**: Python 3.11.2, PyTorch 2.15.0+cpu, pytest 9.2.0 (strict IEEE-754 FP32)  
**Thư mục mục tiêu**: `/working_dir/c_1576c711e877ab7e/work_v394_v3/`  
**Đầu vào tham chiếu**: `audit_v3/code/impl1_summary.md`, `audit_v3/code/impl2_summary.md`

---

## 1. Tổng hợp Trạng thái Cuối cùng (Final Gate — 0 Errors)

| Hạng mục Kiểm chứng | Lệnh thực thi | Kết quả |
|---|---|---|
| Biên dịch cú pháp (`py_compile`) | Toàn bộ file `.py` trong `baselines_clean/`, `scripts/gpu/`, `uav_network/`, `tests/test_v386_w5_uq88_count_reward.py`, `research/zhang_xue/src/zhang_xue/learners/actor_adapter.py` | **425/425 PASS** (0 lỗi) |
| Hồi quy `T3-LIMIT-10` (UQ8.8 Count Reward) | `PYTHONPATH=.:research/zhang_xue/src pytest -v tests/test_v386_w5_uq88_count_reward.py` | **2/2 PASSED** |
| Hồi quy Baseline & Replay | `PYTHONPATH=.:research/zhang_xue/src python3 baselines_clean/test_baselines_and_replay.py` | **5/5 PASSED** (0 hồi quy) |
| Hồi quy Toàn bộ V395 Tracks (Track 1–3) | `PYTHONPATH=.:research/zhang_xue/src pytest -q tests/test_v395_*.py` | **54/54 PASSED** (0 hồi quy) |
| Bộ Test E2E Thống nhất V395 mới | `PYTHONPATH=.:research/zhang_xue/src pytest -v baselines_clean/test_unified_e2e_v395.py` | **31/31 PASSED** |
| Kiểm tra Adversarial (Zero-sync, All-dead, All-invalid, Independent HL-Gauss Resume) | Script probe độc lập monkeypatch `Tensor.item` / `Tensor.__bool__` & stress batch | **100% PASS** (0 user-code host sync, 0 NaN/Inf, bit-exact resume) |

---

## 2. Chi tiết Vòng lặp Kiểm chứng & Sửa lỗi (Repair Loop)

### Vòng 1 — Kiểm tra Ban đầu, Xuất khẩu Package & Chữ ký Test Suite

1. **`py_compile` & Hồi quy có sẵn**:
   - `py_compile` biên dịch 424 file: **0 lỗi**.
   - `pytest -v tests/test_v386_w5_uq88_count_reward.py`: **2/2 PASSED** (xác nhận đóng `T3-LIMIT-10`).
   - `python3 baselines_clean/test_baselines_and_replay.py`: **5/5 PASSED** (0 hồi quy).

2. **Phát hiện #1 — Thiếu export công khai trong `baselines_clean/__init__.py`**:
   - **Hiện tượng**: `baselines_clean/__init__.py` chỉ export các lớp V394 cũ (`CanonicalMATD3FP32`, `CanonicalMASACFP32`, `GpuRingReplayFP32`, `ZeroDriftMaskedAdamFP32`), chưa export các module V395 mới (`normalization_fp32`, `fast_matd3_simbav2_fp32`, `flash_masac_dist_fp32`, `radial_tanh_squash_and_log_det`).
   - **Nguyên nhân gốc**: Nhóm triển khai mới tạo các file độc lập và giữ nguyên `__init__.py` cũ.
   - **Sửa lỗi gọn (Surgical fix)**: Cập nhật `work_v394_v3/baselines_clean/__init__.py` để export đầy đủ và cập nhật `__all__`: `EmpiricalObsNormalizerFP32`, `ReturnScaledRewardNormalizerFP32`, `FastMATD3SimbaV2FP32`, `FastMATD3SimbaV2Config`, `c51_categorical_projection`, `FlashMASACDistFP32`, `FlashMASACDistConfig`, `radial_tanh_xy`, `c51_soft_bellman_projection`, `hl_gauss_target_probs`, `radial_tanh_squash_and_log_det`.

3. **Phát hiện #2 — Sai lệch tên tham số trong bản nháp đầu của `test_unified_e2e_v395.py`**:
   - **Lỗi ghi nhận**: 25/30 test fail do chữ ký gọi hàm trong test chưa khớp API thực tế:
     - Config sử dụng `alive_obs_idx` (không phải `alive_obs_index`), mask rời rạc đọc từ `obs[..., -disc_dim:]`.
     - `GpuRingReplayFP32.add_step` nhận `act_disc` qua keyword-only argument.
     - `c51_categorical_projection`, `c51_soft_bellman_projection`, `hl_gauss_target_probs` nhận `not_terminated` và các tham số `gamma`/`v_min`/`v_max` qua keyword-only.
     - CLI `unified_e2e_train_eval_2xt4.py` dùng `--checkpoint-dir`, `--outer-steps`, `--utd`, `--eval-interval`, `--log-interval`, `--save-full-checkpoint`, và yêu cầu `--self-test` khi chạy môi trường tổng hợp (`Synthetic environment requires --self-test`).
     - `act()` của các agent dùng keyword `explore=True/False` (không phải `deterministic`).
   - **Sửa lỗi gọn**: Đồng bộ toàn bộ chữ ký gọi API và CLI trong `baselines_clean/test_unified_e2e_v395.py`.
   - **Kết quả sau sửa**: **30/30 PASSED** trong 51.08s.

---

### Vòng 2 — Kiểm chứng Adversarial (Zero-Sync, All-Dead/Invalid, Independent Resume & Non-Zero Matured PDR)

1. **Zero-sync Host Audit (Monkeypatch `torch.Tensor.item` & `torch.Tensor.__bool__`)**:
   - `EmpiricalObsNormalizerFP32` (`update`, `normalize`): **0 host syncs**.
   - `ReturnScaledRewardNormalizerFP32` (`update`, `scale`): **0 host syncs**.
   - `GpuRingReplayFP32` (`add_step`, `sample`): **0 host syncs**.
   - `FastMATD3SimbaV2FP32` (`share_param=True/False`) và `FlashMASACDistFP32` (`c51`/`hl_gauss`, `share_param=True/False`): **0 host syncs** trong toàn bộ user code (chỉ có 1 lệnh `.item()` nội bộ của PyTorch CPU `_single_tensor_adam` khi đọc `step_t`; trên CUDA dùng `Adam(fused=True)` nên không có host sync).
   - `evaluate_vectorized()`: **0 lệnh `.item()`** trong toàn bộ vòng lặp horizon (chỉ 1 lần đồng bộ gom `.cpu().tolist()` sau vòng lặp).

2. **All-Dead & All-Invalid Batch Stress Test**:
   - Đưa batch toàn bộ UAV chết (`alive == 0`) và batch toàn bộ mẫu không hợp lệ (`valid_mask == False`) qua `FastMATD3SimbaV2FP32.update()` và `FlashMASACDistFP32.update()`: toàn bộ metric và trọng số đều hữu hạn (**0 NaN/Inf**).

3. **Kiểm tra Resume Chéo Cấu hình (`--independent-param --dist-loss hl_gauss`)**:
   - So sánh chạy liền 6 bước vs chạy 3 bước -> lưu `_full_session.pt` -> `--resume-from` -> chạy tiếp 3 bước cho `flash_masac_dist` (`hl_gauss`, `share_param=False`): **100% khớp từng bit** trên toàn bộ `model_state_dict`.

4. **Phát hiện #3 — Xác minh Matured-PDR > 0 trong `test_eval_vectorized_zero_sync_and_nonzero_matured_pdr`**:
   - **Lỗi ghi nhận**: Test bổ sung dùng `_AlwaysGcsTxAgent` trả về `disc = 1` nên `eval_gcs_offered == 0.0` (AssertionError).
   - **Nguyên nhân gốc**: Trong giao thức Neighbor82 (`SyntheticNeighbor82Env.step`, dòng 291), tuyến `0` là `SILENT`, `1..6` là peer UAV, và tuyến **`7` (`disc_dim - 1`)** mới là `GCS TX`.
   - **Sửa lỗi gọn**: Đổi `_AlwaysGcsTxAgent` sang phát tuyến `7` (`torch.full((e, n), 7, dtype=torch.uint8)`).
   - **Kết quả sau sửa**: `eval_gcs_offered > 0`, `eval_gcs_received > 0`, `0 < eval_matured_pdr_pct <= 100`, và `0` lệnh `.item()` trong `evaluate_vectorized`.

---

### Vòng 3 — Cổng Xác minh Toàn phần Cuối cùng (Final Gate)

Chạy nối tiếp toàn bộ 5 nhóm kiểm tra sau chỉnh sửa cuối cùng:
1. `py_compile`: **425/425 file** biên dịch thành công (**0 lỗi**).
2. `pytest -v tests/test_v386_w5_uq88_count_reward.py`: **2 passed** (`1.70s`).
3. `python3 baselines_clean/test_baselines_and_replay.py`: **5/5 passed, 0 failed**.
4. `pytest -v baselines_clean/test_unified_e2e_v395.py`: **31 passed** (`55.42s`).
5. `pytest -q tests/test_v395_*.py`: **54 passed** (`7.01s`).

**Kết luận**: Toàn bộ hệ thống V395 trong `/working_dir/c_1576c711e877ab7e/work_v394_v3/` đạt **100% PASS với 0 lỗi**; các hạng mục `T3-LIMIT-04`, `T3-LIMIT-05`, `T3-LIMIT-06`, `T3-LIMIT-07`, `T3-LIMIT-10` cùng bộ thuật toán mới (`FastMATD3SimbaV2FP32`, `FlashMASACDistFP32`, `normalization_fp32`, `unified_e2e_train_eval_2xt4.py`) đều đã được kiểm chứng độc lập đầu-cuối.
