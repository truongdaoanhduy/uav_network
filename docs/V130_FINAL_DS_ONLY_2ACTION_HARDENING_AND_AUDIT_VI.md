# V130 — Hoàn Thiện Kịch Bản DS-Only 2-Action XY, Khóa Hẳn Bayes & Vá Triệt Để C105–C110 (28/11/2026)

**Nguồn gốc:** Kế thừa trực tiếp `uav_network_V129_SOURCE`, giữ nguyên 100% byte-identical `30/30` tệp `uav_network/algorithms/`, 2 YAML active (`scenario_v103_ds_only_1km.yaml`, `scenario_v105_ds_rf_stress_1km.yaml`), và khóa `test_v88_active_scope_lock.py`.

## 1. Thẩm định bản vá V129 (`C39` & `C103`) và 5 nhóm bug mới phát hiện + đã vá ở V130 (RED → GREEN)

1. **`C105` — Lệch hậu kỳ `C39` giữa `gcs_tp_active` và `gcs_tp` (ever-latch) + thiếu `termination_reason` trên CPU:**
   - **Nguyên nhân:** V129 đổi `terminated` sang `gcs_tp_active` (15/15), nhưng `scripts/gpu/episode_metrics_v87.py:110` và `scripts/gpu/rollout_v82_contracts.py:80` vẫn đọc `b["gcs_tp"]` (ever-latch), gây mâu thuẫn `gcs_delivery_pct = 100%` nhưng `full15_success = 0.0` khi belief bị drop từ 15 xuống 14. Đồng thời CPU `transition.py` thiếu khóa bitmask `"termination_reason"` (`1|2|4|8`) như Warp.
   - **Bản vá:** Đổi `episode_metrics_v87.py:110` sang `b["gcs_tp_active"]`, bổ sung `current_active_gcs_delivery_pct` song song với `current_latched_gcs_delivery_pct` trong `rollout_v82_contracts.py`, và xuất `"termination_reason"` bitmask trên CPU `transition.py`.
   - **Xác nhận không reward hacking:** Cả CPU (`transition.py:191-215`) và Warp (`mission_v79_kernels.py:420-437`) giữ nguyên `gcs_tp_latch` khi `gcs_tp_active` drop, nên xác nhận lại chỉ khôi phục điều kiện kết thúc, **không thưởng `r_gcs_tp` lần 2**.
2. **`C107` — Khóa hẳn di sản Bayes & vá lỗ hổng biên trong lõi DS-only:**
   - **Nguyên nhân:** `mission_v91_bayesian.py` vẫn tồn tại như dead code có thể bị import nhầm; `fuse_raw_provenance_counts` (`dempster_shafer.py:186`) thiếu kiểm tra count âm; `DSCorrelationMitigator.fused_cell` (`ds_correlation_mitigation.py:129`) cho phép negative indexing `cell_id=-1`; nhánh `shared_coverage_reward` khi `use_uq88_ewma=True` ở CPU `transition.py:352` thiếu nhân `exp(-eta * dt)` so với Warp.
   - **Bản vá:** Đặt `raise ImportError(...)` fail-closed ở `mission_v91_bayesian.py`, chặn count âm và `cell_id` ngoài `[0, num_cells)`, và đồng bộ hệ số suy giảm `exp(-eta * dt)` giữa CPU và Warp. *(Giữ `bayes_prior_occupancy` no-op field và 2 YAML negative fixture vì `test_v121_ds_only_runtime.py` kiểm thử fail-closed trực tiếp trên chúng).*
3. **`C108` — Ô nhiễm bit `safety_reason` từ bước trước & định tuyến nhầm khi `d > 2` trên Warp:**
   - **Nguyên nhân:** `validate_actions_v93` (`mission_v93_validation.py`) OR bit `16` vào `safety_reason[e]` mà không xóa bit `8` (`braking_margin_warning`) còn sót từ bước `t-1`; đồng thời `resolve_compact3_v67` (`inject_v67.py:128`) chỉ kiểm `act <= 0` nên hành động lỗi `d > 2` bị hiểu nhầm là `SHARE_PEERS`.
   - **Bản vá:** Xóa `safety_reason[e] = wp.uint8(0)` ở đầu `validate_actions_v93` và chặn `act <= 0 or act > 2` trong `resolve_compact3_v67`.
4. **`C109` — Dọn dẹp trạng thái MAC Warp (`retries`, `frozen`, `backoff_rem`, `route_dist`) khi drop `max_retx` hoặc hết TTL:**
   - **Nguyên nhân:** Khi gói bị drop do `max_retx` hoặc bị pop do hết TTL trong `events_v67.py` / `mission_v79_reset_obs.py`, kernel quên xóa `frozen`, `backoff_rem`, `route_dist`, `route_mask` — khiến gói mới kế thừa `backoff_rem` cũ hoặc `retries` cũ.
   - **Bản vá:** Reset sạch `active_slot=-1`, `retries=0`, `frozen=0`, `backoff_rem=0`, `route_dist=127`, `route_mask=0` tại cả hai điểm drop/TTL.
5. **`C110` — Chặn trần tràn đồng hồ `int32` microsecond (`horizon <= 1999`) trên Warp:**
   - **Nguyên nhân:** `s.now[e]` là `wp.int32` với `NEVER_US = 2_000_000_000` (2000 s), nhưng `GPUWorldV79Params.validate()` cho phép `horizon <= 32767` khiến bước 1999 bật `s.overflow[e] = 1`.
   - **Bản vá:** Khóa fail-closed `1 <= self.horizon <= 1999` trong `mission_v79.py:73`.

## 2. Đánh giá thẳng thắn tình trạng kịch bản trước Phase 2 (`MATD3` & `MASAC` gốc)

- **Về kỹ thuật phần mềm & logic mô phỏng:** Toàn bộ lỗi code, parity thực thi, rò rỉ action thứ 3 (`C103`), đồng bộ `C39` (`C105`), di sản Bayes (`C107`), MAC/Warp edge cases (`C108–C110`) **đã sạch hoàn toàn**. Không gian hành động khóa đúng **2 action liên tục XY** `(a_x, a_y) in [-1, 1]^2`, `z = 50 m`, `tx_power_w = 0.1 W` cố định, pure-GCS, DS-only.
- **Về 6 gate khoa học còn lại trên Vast.ai (`G01–G06`):** Không còn là bug code cần sửa trước khi chạy baseline nữa, mà là **bộ bằng chứng thực nghiệm** cần chạy trên GPU RTX 3060 (đặc biệt `G06` chính là chạy huấn luyện đầy đủ 900 bước của baseline `MATD3` & `MASAC` gốc qua `scripts/gpu/run_v115_canonical_ds_baseline.py`).
- **Thứ tự lệnh khuyến nghị ngay trên Vast.ai RTX 3060:**
  1. `python -m pytest -q tests/ research/zhang_xue/tests/` (xác nhận toàn bộ 688+ tests PASS với các bản vá V130).
  2. Chạy baseline **MATD3** và **MASAC** gốc (2D XY liên tục, không chế thuật toán) qua `scripts/gpu/run_v115_canonical_ds_baseline.py --algorithm matd3|masac --allow-experimental-physics ...` để thu đường cong hội tụ 900 bước và khép `G06/G08`, sau đó mới làm tối ưu replay buffer `S25` nếu cần nâng capacity trên 12 GiB VRAM.
