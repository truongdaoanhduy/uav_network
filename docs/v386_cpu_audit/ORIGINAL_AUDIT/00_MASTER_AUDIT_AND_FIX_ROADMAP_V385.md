# BÁO CÁO TỔNG HỢP KIỂM TOÁN CHUYÊN SÂU & LỘ TRÌNH SỬA LỖI TẬN GỐC — V385

- **Đối tượng kiểm toán:** `V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210` (commit `9708470ec3ff5447b07f45ceefd72a61ff3710e4`, nhánh `audit/v385-remaining-audit-fixes-20261210`, nền V384 `56a1c547b4b8a95712bc6b9314d7ab70f43f529a`).
- **Chuẩn đối chiếu khoa học & kỹ thuật:** Xue et al. (2026), Zhang et al. (IEEE T-IV 2024), và `UavNetSim-v1` (commit ghim `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`).
- **Quy trình kiểm định 4 pha độc lập (30 tác tử chuyên biệt trên 5 miền `W1`–`W5`):**
  1. **Phase 1 (Dual-Agent Discovery):** 2 chuyên gia độc lập (Agent A & Agent B) kiểm toán từng miền mà không đọc kết quả của nhau.
  2. **Phase 2 (3rd-Agent Independent Arbiter):** Trọng tài thứ 3 đọc trực tiếp mã nguồn V385 (READ-ONLY) và thực thi kiểm chứng số học để phân loại `CONSENSUS_ACCEPTED`, `ARBITER_CONFIRMED`, và `ARBITER_REJECTED (False Positive)`.
  3. **Phase 3 (Dual-Agent Independent Fix Architecture):** 2 kiến trúc sư sửa lỗi độc lập thiết kế bản vá tận gốc (không vá tạm, tôn trọng quy tắc `<= 500 LOC` và bộ kiểm thử hồi quy thực chất).
  4. **Phase 4 (Dual-Fix Synthesis):** Hợp nhất phương án sửa lỗi không xung đột theo làn sóng phụ thuộc (`Wave 0 → Wave 1 → Wave 2`).

## 1. Đánh giá tổng quan bước tiến V382 → V385

Từ V382 sang V385, kho mã đã thực hiện **48 file sửa đổi**, bổ sung **18 module sản xuất mới** (`*_v383.py`, `one_hop_*_v383.py`, `masked_adam_v383.py`, `one_hop_replay_v383.py`, `checkpoints/__init__.py`) cùng **61 file kiểm thử mới** (`test_v383/384/385_*.py`), đạt kết quả chạy CPU `1140 passed, 68 skipped, 20 deselected, 0 failed` (242.12 s; 20 test khóa SHA cũ bị loại trừ và chưa chạy CUDA).

**Các bản vá V383–V385 đã được Trọng tài xác minh đóng thành công (ghi nhận tiến bộ thực chất):**
- Preflight năng lượng hai pha `snapshot_preflight_v383` + `commit_retirement_v383` ghi `step_retired_writeoff_j` (`energy_preflight_v383.py`).
- Hợp nhất trừ năng lượng radio `debit_actual_radio_v383` với kiểm tra `joules < 0.0 -> net.overflow[e] = 1` kết hợp `reject_mac_overflow_v248`.
- Chặn phantom direct-ACK trên radio đã tắt (`event_queue_v383.py:249-250`).
- Snapshot `battery_pre_motion_v384` cho bước cạn pin cuối cùng (`mission_v80.py`).
- Chặn cảm biến ngoài biên AoI (`mission_v79_kernels.py:254-255`), đếm va chạm nhị phân theo từng UAV trong `_zhang_penalty_v284` nhờ `break`, xóa chọn lọc `zhang_violations` khi reset (`diagnostic_reset_v383.py`), công thức giải tích tầm phanh không cắt 4 bước (`mission_v96_backup.py`), hợp nhất khoảng bận CCA cho RX Mode-2 (`source_overlap_v383.py`), và kiểm tra biên blackout Manhattan (`phy_v67.py`).

Tuy nhiên, kiểm toán độc lập xác nhận V385 **chưa sẵn sàng cho thí nghiệm Pilot/GPU dài hạn** vì vẫn tồn tại **9 lỗi CRITICAL**, **50 lỗi HIGH**, cùng một loạt hồi quy mới và bản vá chưa trọn vẹn phát sinh ngay trong các module V383–V385.

## 2. Bảng tổng hợp định lượng kết quả kiểm toán (5 miền W1–W5)

*Lưu ý minh bạch về phạm vi:* Miền `W1` là **Delta Audit** rà soát trực tiếp 48 file sửa đổi, 18 module mới, 58 mục `FIX_REPRODUCED_CPU`, và các phán quyết bác bỏ của V385; các miền `W2`–`W5` kiểm toán toàn diện theo chiều sâu từng phân hệ. Do đó, một số phát hiện trọng tâm của Delta (như hồi quy miễn trừ IDLE `V2-C15`, lỗi `V3-C24`, mẫu số `mean_target_coverage`, `debit_actual_radio_v383`, và Data-Mule Top-K) xuất hiện ở cả góc nhìn Delta (`W1`) lẫn góc nhìn phân hệ (`W2`–`W5`). Toàn bộ **99 mục đã xác nhận** dưới đây đều có bằng chứng `File:Line` trực tiếp trong mã nguồn V385.

| Miền | Tổng xác nhận | CRITICAL | HIGH | MEDIUM | LOW | Consensus (A&B) | Arbiter Confirmed | ACTIVE_NEIGHBOR82 | SHARED_CORE | LEGACY | OPEN (V382) | INCOMPLETE FIX | NEW REGRESSION | BRAND NEW BUG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **W1 — Delta V382→V385** | **17** | 1 | 6 | 9 | 1 | 6 | 11 | 11 | 5 | 1 | 1 | 8 | 2 | 6 |
| **W2 — Neighbor82 & MARL** | **23** | 0 | 11 | 7 | 5 | 9 | 14 | 10 | 10 | 3 | 8 | 6 | 4 | 5 |
| **W3 — Networking vs UavNetSim** | **23** | 1 | 12 | 10 | 0 | 15 | 8 | 15 | 5 | 3 | 12 | 4 | 1 | 6 |
| **W4 — Dynamics, Energy & Moving PHY** | **19** | 4 | 9 | 3 | 3 | 8 | 11 | 13 | 3 | 3 | 8 | 7 | 4 | 0 |
| **W5 — DS Evidence, AoI, Reward & Metrics** | **17** | 3 | 12 | 2 | 0 | 12 | 5 | 12 | 4 | 1 | 10 | 3 | 4 | 0 |
| **TỔNG CỘNG (5 MIỀN)** | **99** | **9** | **50** | **31** | **9** | **50** | **49** | **61** | **27** | **11** | **39** | **28** | **15** | **17** |

- **Bác bỏ báo động giả (`ARBITER_REJECTED`):** **2 lỗi toàn phần** (`W4-A-09` về Euler bán ẩn khớp Zhang 2024 Eq. 1; `W4-A-11` về tia LOS tâm ô lưới 20×20; ngoài ra `V385-W3-R01` bác bỏ cáo buộc zero-out `step_v316_masked_chunk`) và **5 nhánh con / khẳng định phụ** (`V385-W1-R01`, 2 tiểu mục ở W2, 2 tiểu mục ở W4). Xem chi tiết bằng chứng trong `02_REJECTED_FALSE_POSITIVES_LOG_V385.md`.

## 3. Phán quyết dứt khoát về các tuyên bố trọng tâm của V385

### 3.1. Phán quyết về `V382-V3-C24` (Đối xứng kênh PHY) và `V382-V2-C12` (`ALLEGATION_REFUTED_BY_CPU`)
1. **`V382-V3-C24` LÀ LỖI CÓ THẬT 100% (`OPEN_UNFIXED_FROM_V382` — `V385-W1-C02`, `V385-W3-C07`):**
   - Trọng tài đã chạy kiểm chứng trực tiếp FP32 trên `compute_channel_gain_v67` (`phy_v67.py:192-226`) kết hợp `rect_geometry` và `roof_diffraction_v250.py:72-75`: phép dò tia `float32` theo chiều `i → j` so với `j → i` thực sự cho kết quả bất đối xứng (`gain[i, j] != gain[j, i]`), vi phạm nguyên lý đối xứng điện từ.
   - Hồ sơ V385 còn tự mâu thuẫn: file `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` xếp `V382-V3-C24` vào `NOT_INDEPENDENTLY_VERIFIED`, không phải `ALLEGATION_REFUTED_BY_CPU`.
2. **Mục duy nhất mang nhãn `ALLEGATION_REFUTED_BY_CPU` trong CSV là `V382-V2-C12` (`V385-W1-C03`):**
   - Trong `uav_network/algorithms/masac/learner.py:382-387`, tác giả thực tế đã âm thầm sửa một phần từ V383 nhưng lại gắn nhãn bác bỏ cáo buộc, để lại mã chết và vẫn sót sai lệch mục tiêu entropy khi `learn_power=True`.

### 3.2. Kiểm định 58 tuyên bố `FIX_REPRODUCED_CPU`, 18 module mới và 61 file test mới
- **28 bản vá chưa trọn vẹn (`INCOMPLETE_V385_FIX`)** và **15 hồi quy mới (`NEW_REGRESSION`)**: Tiêu biểu gồm:
  - **Miễn trừ `radio_idle_baseline_j` (`V2-C15` → `V385-W1-C01`, `W2-C03`, `W4-C10`, `W5-C04`):** Dùng mặt nạ `active = obs[..., 9] > 0.5` **trước** preflight, nên UAV bị preflight-retire (`0 J` radio) vẫn được cộng `+0.2 J` vào `idle_baseline` của cả đội ⇒ trợ cấp thưởng ảo `+2.0`/UAV nghỉ hưu cho năng lượng TX/RX của đồng đội, đồng thời không lọc `failed == 0` và bỏ sót `train_joint_radio_v345.py`.
  - **Priority `PKT_E2E_ACK` eviction (`V3-C18` → `V385-W3-C01`, `W3-C17`, `W1-C17`):** Đẩy gói `PKT_DATA` trong `_qpush_v67` làm kẹt `pending_valid=1` (deadlock 10 giây), tạo cohort PDR mồ côi, không bảo vệ gói đang `ST_DIFS`/`ST_BACKOFF`, và vô tác dụng trên GCS.
  - **Data-Mule Top-K (`V3-C03` → `V385-W1-C08`, `W3-C16`):** Cắt mất **75.8%** dung lượng gói (chỉ gửi 15/62 ô) khi UAV chuyển tiếp có `own_eligible == 0` và `peer_eligible > 62`.
  - **`debit_actual_radio_v383` (`V385-W1-C07`, `W3-C18`):** Khi tắt một trong hai cờ power control, nuốt trọn airtime HELLO/DATA vào `ack_us` và tính sai năng lượng PA theo `ack_tx_power_w` (bị `WarpParallelMissionV80.__init__` ghi đè `0.1 W`).
  - **Hạch toán năng lượng & `propulsion_j` (`V385-W1-C09`, `W4-C01`, `W4-C02`):** Cộng dồn `total_us` chồng lấp ở Mode-2 mâu thuẫn với hợp khoảng RX union; `train_one_hop_power_v365.py` trừ năng lượng radio chưa kẹp thay vì `step_radio_energy_j` ⇒ `propulsion_j < 0` gây crash `RuntimeError` khi cạn pin trong pha debit radio.
  - **`one_hop_episode_metrics_v383.py` (`V385-W1-C04`, `W2-C01`, `W5-C05`):** Chia `mean_target_coverage` cho tổng số episode kể cả episode `targets == 0`, và đọc `gcs_tp`/`gcs_fp_ever` thay vì trạng thái active.
  - **Điểm mù test & biên 500 LOC (`V385-W1-C06`):** Nhiều test mới chỉ kiểm tra cấu hình đơn lẻ/happy-path mà bỏ qua biên cạn pin preflight, `max_learned_power_w < 0.1`, đa GPU checkpoint, và `train_one_hop_power_v365.py` đang ở biên an toàn **0 dòng** so với giới hạn `500 LOC`.

## 4. Danh mục 9 lỗi CRITICAL (P0 Blockers)

| ID | Miền | Reachability | Trạng thái V385 | Tóm tắt nguyên nhân gốc |
|---|---|---|---|---|
| `V385-W1-C07` | W1 | `SHARED_CORE` | `BRAND_NEW_BUG` | `debit_actual_radio_v383` nuốt trọn HELLO/DATA airtime vào `ack_us` và tính sai năng lượng PA theo `ack_tx_power_w` khi tắt 1 cờ power control. |
| `V385-W3-C01` | W3 | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385_FIX` | Priority `PKT_E2E_ACK` eviction trong `_qpush_v67` làm kẹt `pending_valid=1` (deadlock 10 s), tạo cohort PDR mồ côi và vô tác dụng trên GCS. |
| `V385-W4-C01` | W4 | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385_FIX` | Cộng dồn `total_us` (Mode-2 ACK sidecar chồng lấp) mâu thuẫn hợp khoảng RX union, cắt xén `listen_s`/`decoded_s` và làm thiếu cận `steady_full_step_reserve_j`. |
| `V385-W4-C02` | W4 | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385_FIX` | Hạch toán năng lượng radio không clamp đối nghịch pin clamp `0.0` (`step_radio_energy_j` bị bỏ quên ⇒ crash `propulsion_j < 0`) và `moving_network_endurance_v372` quên trừ `step_retired_writeoff_j`. |
| `V385-W4-C03` | W4 | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V382` | Bẫy farm thưởng khám phá vô hạn (`above[e,c]` bị unlatch) và thiếu hệ số chia `/256.0` UQ8.8 khi `static_raw_count == 0` trong `mission_v288.py`. |
| `V385-W4-C09` | W4 | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V382` | Rò rỉ Oracle niềm tin toàn đội trong `mission_v288.py` (kích hoạt trực tiếp bởi `radio_listen_world_v345.py`). |
| `V385-W5-C01` | W5 | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V382` | Hover Count-Farming & 5× Peer Gossip-Farming vô hạn qua `gcs_max_gain_v364`/`peer_max_gain_v364` (trầm trọng hơn sau IDLE Exemption V385). |
| `V385-W5-C02` | W5 | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V382` | Phần thưởng `r2` (`OMEGA2_V288 = 10.0`) không chốt (unlatched) và bỏ qua ground-truth `truth[e, c]` trong `mission_v288.py`. |
| `V385-W5-C03` | W5 | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V382` | Omniscient Global Fusion trong `mission_v288.py` bỏ qua hoàn toàn mạng 802.11b/Neighbor82, double-counting với `_reward_v79` và thiếu reset ô theo Xue Eq. (12). |

## 5. Lộ trình sửa lỗi tận gốc (Wave 0 → Wave 1 → Wave 2)

Chi tiết code patch, phân tích xung đột A vs B, chiến lược tách module `<= 500 LOC`, và regression test thực chất cho từng lỗi nằm đầy đủ trong thư mục `04_synthesized_root_cause_fixes/`.

- **Wave 0 — Khóa 9 P0 Blockers & Hồi quy Active Neighbor82 (bắt buộc trước mọi Pilot/GPU):**
  1. **Tách helper khỏi `train_one_hop_power_v365.py`** (đưa về `< 430 LOC` để mở biên an toàn trước khi vá).
  2. **Sửa bảo toàn năng lượng & miễn trừ IDLE:** hợp nhất tính airtime không chồng lấp (`union`) trong `radio_energy_v383.py`, sửa nhánh `ack_us` khi tắt power control (`W1-C07`/`W3-C18`), dùng `step_radio_energy_j` đã clamp cho `propulsion_j` (`W1-C09`/`W4-C02`), tính `idle_baseline` theo mask UAV thực sự còn sống **sau** preflight và lọc `failed == 0` (`W1-C01`/`W2-C03`/`W4-C10`/`W5-C04`), xóa 4 buffer V383/V384 trong `_reset_with_device_mask` (`W4-C14`) và xóa bù Kahan `battery_comp` khi pin chạm `0` (`W4-C11`).
  3. **Khóa thưởng ảo & POMDP Oracle:** chặn Hover/Gossip count-farming (`W5-C01`), tách/khóa `mission_v288.py` khỏi đường chạy Neighbor82 hoặc chốt latch `above[e,c]` + đối chiếu `truth[e,c]` + sửa `/256.0` UQ8.8 (`W4-C03`, `W4-C09`, `W5-C02`, `W5-C03`, `W5-C14`).
  4. **Sửa MAC/Queue/Data-Mule:** sửa `_qpush_v67` priority eviction giải phóng đúng `pending_valid` + bảo vệ gói `ST_DIFS`/`ST_BACKOFF` + cập nhật cohort PDR (`W3-C01`, `W3-C17`, `W1-C17`), sửa công thức chia slot Data-Mule Top-K khi `own_eligible == 0` (`W1-C08`/`W3-C16`).
- **Wave 1 — Ổn định MARL, Đối xứng PHY, An toàn bay & Metrics (`SHARED_CORE` + `HIGH`):**
  1. **PHY & MAC Parity:** ép thứ tự cặp chỉ số chuẩn `(min(i,j), max(i,j))` trong `compute_channel_gain_v67` để khôi phục đối xứng điện từ 100% (`W1-C02`/`W3-C07`), bổ sung `s.radio_alive[e, other]` trong `source_overlap_v383.py` (`W1-C13`/`W3-C06`), sửa vi phạm Half-Duplex Direct ACK & thiên lệch thứ tự `t_min` (`W3-C02`, `W3-C03`, `W3-C04`).
  2. **MARL Core:** đồng bộ miền chuẩn hóa công suất `_normalize_prior_power_v385` giữa observation và critic (`W1-C05`/`W2-C10`/`W5-C13`), sửa `RolloutBatchNorm1d` EMA bậc hai (`W2-C07`), báo trạng thái skip bước AMP cho caller (`W2-C22`), mask UAV chết trong `MASAC` & `MATD3` (`W2-C06`, `W2-C21`), sửa `MASAC` entropy target (`W1-C03`), sửa `one_hop_checkpoint_v383.py` đa GPU & RNG (`W2-C05`), và sửa `read_neighbor82_gcs_metrics_v381` đọc trước `auto_reset_gpu()` (`W2-C02`).
  3. **Metrics & Safety:** sửa mẫu số `mean_target_coverage` (`W1-C04`/`W2-C01`/`W5-C05`), lọc UAV chết khỏi `mean_p_hello_w`/`mean_p_data_w` (`W2-C04`/`W5-C15`), nối `v383_control_lost_total` vào `metrics_v313.py` (`W1-C10`/`W1-C11`/`W5-C16`), hoàn thiện `_obstacle3_v385` & kiểm tra va chạm UAV cạn pin (`W4-C04`, `W4-C05`, `W4-C06`).
- **Wave 2 — Chuẩn hóa khoa học Xue/Zhang, Legacy & Test Hardening (`MEDIUM`/`LOW`):**
  - Bật/kiểm định AoI-DS theo Xue Eq. (9) (`W5-C06`), nối `ds_correlation_mitigation.py` (`W5-C10`), sửa Moving PHY V330 (`W4-C07`) & 3D slant distance `roof_diffraction_v250.py` (`W4-C08`), đồng bộ `VanillaMATD3`/`VanillaMASAC`/`train_joint_radio_v345.py` (`W2-C08`, `W2-C09`), gỡ hardcode `6 UAV / 7 radio` (`W3-C14`), và bổ sung bộ regression test thực chất phủ toàn bộ điểm mù của 61 file test mới (`W1-C06`).

## 6. Cấu trúc gói bàn giao

- `00_MASTER_AUDIT_AND_FIX_ROADMAP_V385.md`: Báo cáo tổng hợp điều hành & lộ trình sửa lỗi (tài liệu này).
- `01_ALL_CONFIRMED_ISSUES_MATRIX_V385.csv`: Ma trận đầy đủ 99 lỗi đã được Trọng tài xác minh (ID, Domain, Title, Severity, Verification_Status, Reachability, V385_Status, Prior_V382_ID, File_Location).
- `02_REJECTED_FALSE_POSITIVES_LOG_V385.md`: Nhật ký các phát hiện bị Trọng tài bác bỏ toàn phần & một phần kèm bằng chứng mã nguồn/bài báo.
- `03_arbiter_verified_reports/`: 5 báo cáo Trọng tài độc lập (`domainW1_arbiter.md` .. `domainW5_arbiter.md`).
- `04_synthesized_root_cause_fixes/`: 5 kế hoạch sửa lỗi tận gốc đã hợp nhất không xung đột (`domainW1_synthesized_fix_plan.md` .. `domainW5_synthesized_fix_plan.md`).
- `05_raw_dual_agent_discovery/`: 10 báo cáo kiểm toán thô độc lập của Agent A & B (`domainW{1..5}_agent{A,B}.md`).
- `06_raw_dual_agent_fixes/`: 10 bản thiết kế sửa lỗi thô độc lập của Fix Architect A & B (`domainW{1..5}_fix{A,B}.md`).
- `07_v382_to_v385_exact_diff.txt`: Danh sách diff SHA256 chính xác giữa V382 và V385.
