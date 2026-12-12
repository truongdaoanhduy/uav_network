# NHẬT KÝ CÁC PHÁT HIỆN BỊ BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES) — V387

Tổng số phát hiện bị bác bỏ sau kiểm chứng trực tiếp trên mã nguồn V387: **9**

## [Y1] Y1-R01: Bác bỏ nhận định của Agent B (`Y1-B-06`) cho rằng `result['neighbor82_production_metrics']` bị xóa bởi `world.auto_reset_gpu()`

### [Y1-R01] Bác bỏ nhận định của Agent B (`Y1-B-06`) cho rằng `result['neighbor82_production_metrics']` bị xóa bởi `world.auto_reset_gpu()`
- **Trạng thái thẩm định:** ARBITER_REJECTED (Partial False Positive)
- **Nguồn phát hiện:** Agent B (`Y1-B-06`, dòng 269)
- **Bằng chứng bác bỏ trên mã nguồn V387:** Tại `train_one_hop_power_v365.py:462-463`, chỉ `read_neighbor82_gcs_metrics_v381(world.network)` (`metrics_v312.py`) đọc các bộ đếm bị xóa khi reset; ngược lại `read_neighbor82_production_metrics_v381(world.network)` (`metrics_v313.py`) đọc các mảng `prod_*` tích lũy không bị xóa bởi `auto_reset_gpu()`. (Phần `neighbor82_gcs_metrics` bị xóa sau reset là đúng và đã được ghi nhận vào `Y1-C05`).

## [Y1] Y1-R02: Bác bỏ số đếm LOC chênh +1 dòng trên 5 file trong báo cáo Agent B (`Y1-B-05`)

### [Y1-R02] Bác bỏ số đếm LOC chênh +1 dòng trên 5 file trong báo cáo Agent B (`Y1-B-05`)
- **Trạng thái thẩm định:** ARBITER_REJECTED (Counting Error)
- **Nguồn phát hiện:** Agent B (`Y1-B-05`, dòng 210–234)
- **Bằng chứng bác bỏ trên mã nguồn V387:** Agent B ghi `train_one_hop_power_v365.py = 495`, `masac/learner.py = 495`, `one_hop_energy_ledger_v386.py = 88`, `gcs_information_gain_v387.py = 62`, `one_hop_metrics_v387.py = 56`. Kiểm đếm thực tế số dòng (`len(read_text().splitlines())`) trên mã nguồn V387 lần lượt là **`494`, `494`, `87`, `61`, `55`** (khớp chính xác với Agent A). Riêng vi phạm `inject_v67.py = 550 LOC > 500 LOC` là chính xác và đã được ghi nhận vào `Y1-C04` & `Y1-C08`.

## [Y2] Y2-R01: Bác bỏ một phần khẳng định `neighbor82_production_metrics` bị xóa trắng bởi `world.auto_reset_gpu()`

### [Y2-R01] Bác bỏ một phần khẳng định `neighbor82_production_metrics` bị xóa trắng bởi `world.auto_reset_gpu()`
- **Nguồn phát hiện:** Agent A (`Y2-A-06`) + Agent B (`Y2-B-06`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:50-60, 97-105, 125-144`; `scripts/gpu/train_one_hop_power_v365.py:463`
- **Bằng chứng bác bỏ trên mã nguồn V387:** `metrics_v313.py` giữ nguyên SHA-256 từ V386; `read_neighbor82_production_metrics_v381` đọc các bộ đếm tích lũy xuyên episode (`v313_gcs_offered_total`, `v313_gcs_received_total`, `v313_completed_episodes`, v.v.) đã được `reset_v67` cộng dồn **trước khi** reset thanh ghi per-episode. Do đó các chỉ số `completed_*` và `all_at_stop_*` không bị xóa bởi `world.auto_reset_gpu()`. Chỉ có snapshot `result['neighbor82_gcs_metrics']` (dòng `462`) và lỗi gán `None` toàn đợt chạy khi 1 tập `cohort_invalid` (`one_hop_metrics_v387.py:52, 54`) là tồn tại thật — đã ghi nhận tại `Y2-C06`.

## [Y2] Y2-R02: Bác bỏ một phần khẳng định `precision.py` tăng `count["applied"] += 1` vô điều kiện kể cả khi bước tối ưu bị skip

### [Y2-R02] Bác bỏ một phần khẳng định `precision.py` tăng `count["applied"] += 1` vô điều kiện kể cả khi bước tối ưu bị skip
- **Nguồn phát hiện:** Agent A (`Y2-A-13`)
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/core/precision.py:112-121, 139-145`
- **Bằng chứng bác bỏ trên mã nguồn V387:** `precision.py` giữ nguyên SHA-256 từ V386: nhánh non-FP16 (`L112-121`) không có cơ chế skip bước, còn nhánh FP16 (`L139-145`) đã kiểm tra `if torch.isfinite(torch.stack(norms)).all():` trước khi gọi `scaler.step()` và tăng `count["applied"] += 1`. Phần lỗi thực sự (thiếu sàn dương cho `state["scale"]` ở `L156`) đã được ghi nhận tại `Y2-C21`.

## [Y2] Y2-R03: Bác bỏ một phần khẳng định `canonical_continuous.py` thiếu mask loại trừ UAV chết khỏi tổn thất actor/critic

### [Y2-R03] Bác bỏ một phần khẳng định `canonical_continuous.py` thiếu mask loại trừ UAV chết khỏi tổn thất actor/critic
- **Nguồn phát hiện:** Agent A (`Y2-A-12`)
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/baselines/canonical_continuous.py:219-220, 247-255, 312, 403-405, 428-440, 451-455`
- **Bằng chứng bác bỏ trên mã nguồn V387:** `canonical_continuous.py` giữ nguyên SHA-256 từ V386 và đã triển khai đầy đủ `alive = (obs[:, i, 9] > 0.5)` trong `act_batch`/`update` của cả `CanonicalContinuousMATD3` lẫn `CanonicalContinuousMASAC`, đồng thời dùng `MaskedAdamV383` cho `alpha_opt`. Lỗi thiếu mask UAV chết chỉ nằm ở `vanilla.py` và `vanilla_masac.py` — đã ghi nhận tại `Y2-C25`.

## [Y3] Y3-R01: Bác bỏ cáo buộc `step_v316_masked_chunk` thiếu bước zero-out các bộ tích lũy airtime/energy

### [Y3-R01] Bác bỏ cáo buộc `step_v316_masked_chunk` thiếu bước zero-out các bộ tích lũy airtime/energy
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Nguồn phát hiện:** Agent A (`Y3-A-16` #3)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v316_chunk.py:14-24`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:433-446`
- **Bằng chứng bác bỏ từ mã nguồn V387:**
  1. `step_v316_masked_chunk` và `step_v67` đều chỉ gọi trực tiếp `_step_v67_lane(...)` và tuân theo cùng một hợp đồng xóa bộ đệm từ phía host caller trước mỗi bước.
  2. Tệp `events_v316_chunk.py` không có caller sản xuất nào trong mã nguồn V387 (chỉ dùng trong kiểm thử đối chứng).

## [Y4] Y4-R01: Lấy mẫu 1 tia tại tâm ô lưới 3D trong cảm biến (`Y4-A-17`)

### [Y4-R01] Lấy mẫu 1 tia tại tâm ô lưới 3D trong cảm biến (`Y4-A-17`)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Nguồn phát hiện:** Agent A (`Y4-A-17`)
- **Vị trí tham chiếu:** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`
- **Lý do bác bỏ (Bằng chứng mã nguồn V387):** Việc kiểm tra tầm nhìn (LoS) từ vị trí UAV tới tâm ô lưới là phép rời rạc hóa chuẩn cho bản đồ xác suất theo ô (belief grid) nhằm giữ chi phí GPU $O(1)$ mỗi ô. Đây không phải lỗi lập trình hay sai sót toán học.

## [Y4] Y4-R02: Tích phân Euler bán ẩn `pos += v_new * dt` (`Y4-A-18`)

### [Y4-R02] Tích phân Euler bán ẩn `pos += v_new * dt` (`Y4-A-18`)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Nguồn phát hiện:** Agent A (`Y4-A-18`)
- **Vị trí tham chiếu:** `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`
- **Lý do bác bỏ (Bằng chứng mã nguồn V387):** Phép cập nhật `v_new` trước rồi mới tính `pos += v_new * dt` khớp đúng với phương trình động học rời rạc Eq. (1) trong bài báo gốc Zhang (2024) và hoàn toàn nhất quán với việc đánh dấu `above[e, c]` theo vị trí cuối bước trong `zhang_once_per_cell_v387`.

## [Y4] Y4-R03: Tiểu mục chênh lệch `uav_mass_kg = 2.0` vs `m = 1.0` trong Shield (`Y4-B-13` tiểu mục)

### [Y4-R03] Tiểu mục chênh lệch `uav_mass_kg = 2.0` vs `m = 1.0` trong Shield (`Y4-B-13` tiểu mục)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Nguồn phát hiện:** Agent B (`Y4-B-13` tiểu mục)
- **Vị trí tham chiếu:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:99-106`
- **Lý do bác bỏ (Bằng chứng mã nguồn V387):** Trong `mission_v80_shield.py:99-106`, lực đẩy tối đa được tính theo `Fmax = m * a_max` rồi chia lại cho `m` khi tính gia tốc giới hạn nên giá trị `uav_mass_kg` tự triệt tiêu hoàn toàn, không gây sai lệch động lực học.

