# NHẬT KÝ CÁC MỤC BỊ TRỌNG TÀI BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES) — V386

Tổng số mục bị bác bỏ: **8** (`X1-R01`, `X2-R01`..`X2-R03`, `X3-R01`, `X4-R01`..`X4-R03`; Domain X5: `0` bác bỏ).

## Domain X1

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [X1-R01] Bác bỏ các trích dẫn tên file test và tên biến/số dòng không tồn tại trong báo cáo Agent B (`domainX1_agentB.md`)
- **Trạng thái thẩm định:** ARBITER_REJECTED (Citation / Snippet Error)
- **Nguồn phát hiện:** Agent B (`X1-B-03`, `X1-B-04`, `X1-B-09`, phần 2)
- **Bằng chứng bác bỏ trên mã nguồn V386:**
  1. **Tên file test không tồn tại:** Agent B (`X1-B-09`) trích dẫn `tests/test_v386_phy_reciprocity.py`, `tests/test_v386_w2_c01_coverage_checkpoint.py`, `tests/test_v386_w1_c01_funded_idle_baseline.py` (và tương tự `test_v386_w3_c01_ack_eviction_pending.py`). Trên thực tế, 10 file test trong `tests/` là `test_v386_w1_c01_idle_baseline.py`, `test_v386_w1_c07_e2e_ack_classification.py`, `test_v386_w1_c07_radio_airtime.py`, `test_v386_w3_c01_ack_pending.py`, `test_v386_w3_c07_phy_roof_reciprocity.py`, `test_v386_w3_c20_blackout_np_parity.py`, `test_v386_w4_c02_energy_ledger.py`, `test_v386_w4_c02_radio_clamp.py`, `test_v386_w5_coverage_mean.py`, `test_v386_w5_uq88_count_reward.py`.
  2. **Tên biến/snippet không khớp nguyên văn:** Tại `X1-B-03`, Agent B viết `state != ST_DIFS` và `s.tx_slot`, trong khi mã nguồn V386 thực tế tại `mac_storage_v383.py:80-94` là `int(s.state[e,r]) != ST_DIFS` và `s.active_slot[e, r]` (khớp nguyên văn với Agent A).
  3. **Số dòng chênh 1 dòng:** Agent B ghi `one_hop_energy_ledger_v386.py` là `68` dòng và `train_one_hop_power_v365.py` là `482` dòng; kiểm đếm thực tế trên V386 là `67` và `481` dòng.
  *(Lưu ý: Chỉ bác bỏ phần trích dẫn sai lệch; bản chất kỹ thuật của các lỗi tương ứng đã được Trọng tài xác minh lại trên mã nguồn thật và ghi nhận vào `X1-C05`, `X1-C02`, `X1-C10`.)*

## Domain X2

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [X2-R01] Bác bỏ một phần khẳng định `neighbor82_production_metrics` bị xóa sạch bởi `world.auto_reset_gpu()`
- **Nguồn phát hiện:** Agent A (`X2-A-05`) + Agent B (`X2-B-06`)
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:50-60, 97-105, 125-144`; `scripts/gpu/train_one_hop_power_v365.py:450`
- **Bằng chứng bác bỏ trên mã nguồn V386:** Xác minh SHA-256 và đọc trực tiếp `metrics_v313.py:50-60, 97-105, 125-144` cho thấy `read_neighbor82_production_metrics_v381` đọc các bộ đếm tích lũy xuyên episode (`v313_gcs_offered_total`, `v313_gcs_received_total`, `v313_gcs_delays_total_us`, `v313_completed_episodes`, v.v.) đã được `reset_v67` cộng dồn **trước khi** xóa thanh ghi per-episode. Do đó các chỉ số `completed_*` và `all_at_stop_*` trong `result['neighbor82_production_metrics']` **không bị xóa** bởi `world.auto_reset_gpu()` (chỉ `active_episode_*` về `0` cho các world vừa reset). Chỉ có `result['neighbor82_gcs_metrics']` (`metrics_v312.py`) mới thực sự bị mất dữ liệu per-episode — đã được xác nhận tại `X2-C06`.

### [X2-R02] Bác bỏ một phần khẳng định `precision.py` tăng `count["applied"] += 1` vô điều kiện kể cả khi bước cập nhật bị skip
- **Nguồn phát hiện:** Agent A (`X2-A-15`)
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/core/precision.py:112-121, 139-145`
- **Bằng chứng bác bỏ trên mã nguồn V386:** Tại nhánh non-FP16 (`L112-121`), `step_actor_optimizers`/`step_optimizer` không có cơ chế skip bước (khi `check_finite=True`, gradient không hữu hạn sẽ ném `FloatingPointError` ngay lập tức, không đi tới dòng `120`). Tại nhánh FP16 (`L139-145`), dòng `139` kiểm tra `if torch.isfinite(torch.stack(norms)).all():` trước khi gọi `scaler.step(optimizer)` và tăng `count["applied"] += 1`, nên mọi trường hợp overflow đều rẽ sang `else:` (`count["skipped"] += 1` ở dòng `159`). Phần lỗi thực sự còn lại (thiếu sàn dương cho `state["scale"]` ở dòng `156`) đã được xác nhận tại `X2-C20`.

### [X2-R03] Bác bỏ một phần khẳng định `canonical_continuous.py` thiếu mask loại trừ UAV chết khỏi tổn thất actor/critic
- **Nguồn phát hiện:** Agent A (`X2-A-14`)
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/baselines/canonical_continuous.py:219-220, 247-255, 312, 403-405, 428-440, 451-455`
- **Bằng chứng bác bỏ trên mã nguồn V386:** Đọc trực tiếp `canonical_continuous.py` cho thấy cả `CanonicalContinuousMATD3` (`L219-220, 247-255`) và `CanonicalContinuousMASAC` (`L403-405, 428-440, 451-455`) đều đã kiểm tra `alive = (obs[:, i, 9] > 0.5)`, bỏ qua actor khi `not bool(alive.any())`, nhân `alive` vào `loss_a` và `alpha_loss`, đồng thời dùng `MaskedAdamV383` cho `self.alpha_opt` (`L312, 452`). Lỗi thiếu mask UAV chết chỉ tồn tại trong `vanilla.py` và `vanilla_masac.py` — đã được xác nhận tại `X2-C25`.

## Domain X3

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [X3-R01] Bác bỏ cáo buộc `step_v316_masked_chunk` thiếu bước zero-out các bộ tích lũy airtime/energy
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Nguồn phát hiện:** Agent A (`X3-A-18` #3)
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v316_chunk.py:14-24`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:433-446`
- **Bằng chứng bác bỏ từ mã nguồn V386:**
  1. `step_v316_masked_chunk` và `step_v67` đều chỉ gọi trực tiếp `_step_v67_lane(...)` và tuân theo cùng một hợp đồng xóa bộ đệm từ phía host caller trước mỗi bước.
  2. Tệp `events_v316_chunk.py` có **0 production callers** trong toàn bộ mã nguồn V386 (chỉ được gọi trong `tests/test_v316_chunk_equivalence.py`).

## Domain X4

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [X4-R01] Cảm biến 3D chỉ bắn 1 tia tới tâm ô `(cx, cy, 0)` trên ô `50m × 50m` (`X4-A-17`)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Lý do bác bỏ & Bằng chứng:** Tại `mission_v79_kernels.py:273-299`, bản đồ trinh sát là lưới rời rạc $20\times 20$ ô ($50\text{ m}\times 50\text{ m}$), mỗi ô được đại diện bằng tâm ô khớp với mô hình rời rạc hóa trong Zhang et al. (2024) Eq. (2). Kiểm tra tia LOS 3D tới tâm ô là thiết kế mô hình rời rạc chuẩn (`RESEARCH_DESIGN`), không phải lỗi lập trình.

### [X4-R02] Tích phân Euler bán ẩn `pos += v_new * dt` (`X4-A-19`)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Lý do bác bỏ & Bằng chứng:** Zhang et al. (2024) Eq. (1) định nghĩa tường minh $u_{i,t+1} = u_{i,t} + v_{i,t+1}\Delta t$. Do đó `pos += vx * dt_s` tại `zhang_no_shield_v284.py:34-35` và `mission_v80_shield.py:458-459` khớp 100% với đặc tả toán học của bài báo gốc (chính Agent A cũng đã tự tái phân loại thành `INFO / RESEARCH_DESIGN`).

### [X4-R03] Tiểu mục sai lệch khối lượng `uav_mass_kg = 2.0` vs `m = 1.0` (thuộc `X4-B-12`)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Lý do bác bỏ & Bằng chứng:** Tại `mission_v80_shield.py:99-106`, lực cực đại được đặt `Fmax = m * a_max`, nên gia tốc cập nhật là `vx = vel + ax * force_scale * a_max * dt_s` — khối lượng $m$ triệt tiêu hoàn toàn và động học bất biến theo $m$. Giá trị `uav_mass_kg = 2.0` trong `rotary_energy.py:28` là tham số trọng lượng $W = mg$ của mô hình đẩy Zeng (2019), không có mâu thuẫn vật lý nào.

## Domain X5

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

- **Tổng số lỗi bị bác bỏ (`ARBITER_REJECTED`):** **0**  
  *(Tất cả 17 phát hiện của Agent A và 18 phát hiện của Agent B đều tương ứng với các lỗi hoặc vấn đề thiết kế có thật sau khi Arbiter kiểm chứng trực tiếp mã nguồn V386.)*

### Hiệu chỉnh chi tiết trích dẫn nhỏ trong báo cáo Discovery
1. **Hiệu chỉnh cho `X5-B-03` (thuộc `X5-C03`):** Agent B trích nhầm `mission_v288.py:114-121` là `components[e, 0] = r1` và `reward[e] = r1 + r2 + pen`. Thực tế mã nguồn V386 tại `mission_v288.py:113-117` là `reward[e] += r1 + r2`, `components[e, 0] += r1`, `components[e, 1] += r2`. Bản chất lỗi (trộn `delivered` và `r2` trong `components[e, 1]`, bỏ qua 802.11b, thiếu reset Xue Eq. 12) vẫn hoàn toàn đúng.

