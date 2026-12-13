# Báo cáo kiểm tra KPI & sẵn sàng Warp CUDA/FP32 — V395

## Kết luận ngắn bằng tiếng Việt

Ngày kiểm tra: 13/12/2026. Đã kiểm tra bản gốc V395 `ba22e59` và bản V395 cập nhật, giữ nguyên hai thuật toán **MATD3/MASAC** cùng ba mức công suất RF HELLO/DATA/ACK học riêng biệt trong khoảng **0,025–0,1 W**, `ds_aoi_eta=0` và `raw_u16_count`.

**Nhóm KPI**: `A-04/E-04` đã tách vi phạm ra ngoài bản đồ khỏi va chạm tòa nhà/UAV; `A-03/E-05` đã loại phần pin xóa sổ khỏi năng lượng tiêu thụ thực; `E-11` đếm số UAV còn sống sau bước. Đây là **5 mã lỗi đã sửa trong những đợt trước**, không được cộng thêm vào tổng số lỗi lần này. Tuy nhiên, hiện vẫn phải phân biệt *blackout AoI* với *GCS Data AoI* và việc tiêu hao pin dự phòng với điện năng thật.

**Nhóm CUDA/FP32**: `E-07` đã vá đường đọc Warp trong stream hiện tại nhưng **chưa chạy GPU**; `E-09` đã thêm phép tính DS đối xứng FP32 (23 test đạt) nhưng nhánh bất đối xứng vẫn FP64; `E-14` đã sửa đường hiển thị công suất và observation 91D; `E-15` giảm điểm đồng bộ thừa và sửa khôi phục checkpoint nhưng còn `bool(done.any())`; `C-05` tích hợp ba công suất RF qua một API kiểm tra chung của runner V395 nhưng vẫn có setter ACK lịch sử. **Bốn mục E-09/E-14/E-15/C-05 chỉ được tính là sửa một phần trên CPU.** `E-08` còn lỗi đọc observation hai lần mỗi bước khi `auto_reset=True`.

**Bằng chứng**: bộ hồi quy CPU chọn lọc **264 PASS, 8 SKIP**; MATD3/MASAC thực chạy **4/4 smoke test CPU**; bộ so sánh MAC của UavNetSim còn **7 FAIL/42 PASS** nhưng *đúng 7 FAIL này đã có trên V395 nguyên gốc*, phần chênh khoảng 1 µs chưa sửa. Clore không kết nối được nên chưa thể xác nhận CUDA. Tất cả các log RED/GREEN và mã nguồn đầy đủ nằm trong gói ZIP.

**Tổng 72 mã kiểm toán**: **15 sửa và test CPU đạt; 4 sửa một phần CPU; 1 đã vá nhưng chưa test CUDA; 34 còn mở; 12 không hoạt động trong cấu hình hoặc chỉ là ablation chưa xác minh; 6 không phải lỗi/không áp dụng.** Không nên nói đã sửa sạch tất cả.

---

# V395: KPI / Warp FP32 / CUDA readiness / 3RF CPU-first audit

Date: 2026-12-13. Parent V395: `ba22e593abfbf9821498954cce5c037e1492775c`.
Branch/worktree: `fix/v395-audit-cpu-correctness-20261212` (uncommitted), preserving original V395. This package also contains earlier reward, reset, collision and one-hop relay CPU patches. **No GPU execution**: Clore returned `UNAVAILABLE: Connection failed` and Sandbox has no NVIDIA CUDA driver. Full repository was **not** proven bug-free.

## 1. Original five KPI issue IDs — already repaired in previous CPU phase

- **A-04 / E-04**: step `zhang_violations[:,0]` (building penetration) and `[:,1]` (UAV-UAV proximity) -> `collision`. `[:,2]` -> `out_of_bounds` separately. Do not read episode-latched `safety_reason` for per-step collision. This is a geometry-risk KPI, **not an actual impact event**.
- **A-03 / E-05**: `energy_j=sum(max(0, pre_battery-post_battery-step_retired_writeoff_j))`; report battery delta and retirement writeoff separately. Note `A-03` includes reserve-conservatism concerns outside the KPI itself (not claimed solved); likewise E-05 historically includes a separate AoI naming claim. `eval_aoi_mean` is labeled **blackout UAV AoI in steps**, not GCS Data AoI, and must not be interpreted as GCS Data AoI.
- **E-11**: `alive_count` uses `alive_after=self._read_alive_direct()` after world step, before reset; `alive_pre` is retained for the active-power/funded-radio denominator.
- Evidence: `tests/test_v395_audit_new_regressions.py`, `tests/test_v395_fp32_cuda_kpi_c05_e14_e15.py`, and full selected CPU regression.

## 2. New GPU/CUDA and 3RF issue audit by ID

| ID | Verified root cause and actual repair | Status | Unresolved boundary |
|---|---|---|---|
| E-07 | `_read_obs()` and `_read_alive_direct()` did not own Warp stream scope, relying on callers. Added nested `with self._warp_scope()`, alongside previously fixed `__init__`, `obs_dim`, `reset`. `_warp_scope` now uses NVIDIA Warp `ScopedStream(..., sync_enter=True, sync_exit=False)` to establish stream order without host-blocking. | `PATCHED_GPU_UNVERIFIED` | Can't prove non-default CUDA stream race-free without real CUDA execution; test added but SKIP. |
| E-08 | `auto_reset=True` calls `_read_obs()` **twice** every step, verified by instrumenting two calls vs one with `auto_reset=False`. A full zero-host-sync fix requires masked post-reset observation for only completed environments; merging blindly loses terminal `next_obs` used by replay. | `OPEN_NOT_VERIFIED` | **Not fixed.** Previous audit also flags redundant V89/V339/V347 peer observation kernels; no safe GPU perf fix validated. |
| E-09 | Original `_ds_v79` always multiplied FP64 for all DS fusion. In V395 raw-count `ds_mf=ds_me=0.8`, new fast branch computes `delta=(n-p)*float32(logmf)` before large products, only FP32 likelihood math in symmetric case. Asymmetric likelihood retains original FP64 fallback. | `PARTIAL_CPU_TESTED` | CPU numeric parity 23 PASS; no PTX/SASS, kernel throughput or CPU/GPU reward parity. FP64 is not globally eliminated, do not claim all-FP32 project. |
| E-14 | `one_hop_action_units_v383.P_MAX=0.5` belongs to prior pilots, not canonical V395 action mapping (`P_MAX_W=.1`). Fixed pilot output metadata to report `max_learned_power_w`; added V395 91D ACK-prior observation support without fixed-head pruning; CPU checks remain strict and CUDA avoids default host checks; `UAV_V330_DYNAMIC_PHY_CPU=1` now fails closed for Neighbor82 instead of silently changing production PHY. | `PARTIAL_CPU_TESTED` | Legacy .5W normalization preserved on purpose. External scripts using the older mapping still need config-specific review; no GPU profile confirmation. |
| E-15 | Removed unused `neighbor82_snapshot_before_reset_v388` eval read, replaced checkpoint `dst.numpy().dtype` D2H with `wp.dtype_to_numpy(dst.dtype)`, reloaded supported tensors with `wp.copy`; retained host upload for unsupported torch unsigned types. Guarded `diagnostic_reset_v383` kernel under `HAS_WARP`; auto CPU strict / CUDA non-host strict defaults for related radio APIs. | `PARTIAL_CPU_TESTED` | `one_hop_episode_metrics_v383.capture_completed_episodes` **still has `bool(done_t.any())` and `torch.float64`**, tested by source diagnostic. Further GPU-native event compaction is required; user asked not to fake zero-sync. |
| C-05 | Existing canonical adapter wrote `ACK` before validating HELLO/DATA, allowing invalid actions to partially mutate GPU settings. New production `step_radio_power(..., ack_power_w=...)` validates full 3RF + action shape/dtype/device, uses matching FP32 tolerance `1e-7` before writing first power; unified MATD3/MASAC runner and V365 trainer use this API. | `PARTIAL_CPU_TESTED` | Legacy `set_ack_power_v392()` immediate setter remains for frozen V392 tests, so NOT every external direct-call path is atomic; CUDA error handling and multi-stream race unverified. |

## 3. CPU RED/GREEN evidence

1. `V395_E07_C05_E14_E15_RED_BEFORE_20261213.log`: **8 FAILED, 1 PASS** before fixes.
2. `V395_E07_C05_E14_E15_GREEN_CPU_20261213.log`: **9 PASS** after initial patches.
3. `V395_E15_STRICT_DEFAULTS_CPU_RED_20261213.log` -> `V395_E15_STRICT_DEFAULTS_CPU_GREEN_20261213.log`: CPU strict autodetection RED->GREEN, **11 PASS**.
4. `V395_E07_SCOPE_TRANSITION_RED_20261213.log` -> `V395_E07_SCOPE_TRANSITION_GREEN_20261213.log`: stream dependency parameter RED->GREEN, **1 PASS**.
5. `V395_E09_FP32_BRANCH_RED_BEFORE.log` -> `V395_E09_FP32_SYMMETRIC_NUMERIC_CPU_GREEN.log`: explicit FP32 branch RED->GREEN, **23 PASS** against numerical references and existing asymmetric DS regressions.
6. `V395_GPU_READINESS_C05_E09_E14_E15_INTEGRATION_CPU_20261213.log`: 99 PASS and 1 FAIL from an unsupported `torch.uint64` -> `wp.from_torch` checkpoint path. **This regression WAS FIXED**, `V395_E15_UNSIGNED_RESUME_CPU_GREEN_20261213.log` 2 PASS.
7. `V395_GPU_READY_KPI_RF_DS_CHECKPOINT_INTEGRATED_CPU_20261213.log`: 121 PASS.
8. `V395_FINAL_KPI_GPU_READINESS_FP32_ALL_CPU_20261213.log`: **264 PASS, 8 SKIP, 0 FAIL** (selected broad regression).
9. `V395_FINAL_GPU_READINESS_CPU_WARP_{matd3,masac}_{zhang_oracle_v392,gcs_delivered_v393}.log`: **4/4 processes EXIT 0**. 2 environments, 8 outer steps, 6 optimizer updates each; these are smoke runs, NOT RL convergence demonstrations. Short-horizon PDR may be null due to no matured cohort.
10. **Known outside this selected suite**: `V395_FINAL_UAVNETSIM_V316_PARITY_20261213.log` **7 FAIL, 42 PASS**, exactly same seven time-exact source SimPy MAC trace failures in original `ba22e59` (`V395_SOURCE_PARITY_V316_PRISTINE_ba22e59.log`). Timing mismatch about 1 microsecond remains **unfixed**.
11. `V395_CUDA_ACCEPTANCE_SKIPPED_NO_DRIVER_20261213.log`: 2 SKIP. No Clore/GPU validation.

## 4. Scientific semantics preserved

- Canonical **MATD3 + MASAC only**; experimental FastMATD3-SimbaV2 / FlashMASAC-Distributional removed from runnable source. Three independently learned HELLO/DATA/ACK powers bound to 0.025--0.100 W for V395 Neighbor82. Legacy 0.5 W experimental functions are preserved separately, not part of canonical 3RF actor.
- Xue AoI per-sample discount intentionally disabled: `ds_aoi_eta=0`; `static_raw_count=True` (`raw_u16_count`). Zhang exploration/discovery reward patch, GCS verification, swept collision risk and independent one-hop relay guard remain.
- Fast DS branch only valid with equal DS log masses. It is an optimization hypothesis that requires GPU performance testing and CPU/CUDA per-episode metric parity; 23 passing CPU unit tests cannot prove speed on T4.
- Warp documentation: https://nvidia.github.io/warp/v1.18/api_reference/_generated/warp.ScopedStream.html ; https://nvidia.github.io/warp/v1.18/api_reference/_generated/warp.stream_from_torch.html ; https://nvidia.github.io/warp/v1.18/user_guide/faq.html . Use nonblocking stream lifetime precautions.

## 5. Status over all 72 original audit issue IDs

**15 `FIXED_CPU_TESTED`**, **4 `PARTIAL_CPU_TESTED`** (C-05/E-09/E-14/E-15), **1 `PATCHED_GPU_UNVERIFIED`** (E-07), **34 `OPEN_NOT_VERIFIED`** (including E-08), **12 `NOT_ACTIVE_OR_ABLATION_UNVERIFIED`**, and **6 `NOT_A_DEFECT_OR_NOT_APPLICABLE`**. Total = 72. **Do not add 4 partial entries to the 15 fixed.** Five KPI issue IDs are already within the original 15.

## 6. Runbook and gates

```bash
cd source
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
python -m pytest -q tests/test_v395_fp32_cuda_kpi_c05_e14_e15.py tests/test_v395_ds_symmetric_fp32_path.py tests/test_v395_reward_b01_b03_repair.py tests/test_v395_six_limit_real_regressions.py
# When and ONLY when Clore GPU is accessible and CUDA driver valid:
nvidia-smi
python -m pytest -q -rs tests/test_v395_cuda_stream_fp32_acceptance.py
python -m pytest -q -rs tests/test_v306_swept_penalty_optin.py
```

Next GPU gates to count as verified: actual T4/RTX FP32 DS kernel microbenchmark (vs original V395 FP64), staged and direct RF 3-head non-default stream tests, complete CPU/CUDA parity of geometry/rewards/PDR for seeded fixed observations, zero-sync profiling (no per-step D2H), and prolonged parallel training with checkpoint/resume. The remaining 7 MAC 1us source parity failures must be resolved separately; the GPU cannot make that CPU reference discrepancy disappear.
