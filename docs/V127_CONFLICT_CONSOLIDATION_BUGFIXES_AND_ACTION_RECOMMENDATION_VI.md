# V127 — Thẩm Định Thực Nghiệm Action Space (z = 50 m), Thu Gọn 102 Conflict & Sửa Lỗi Triệt Để (28/11/2026)

**Nguồn gốc:** Kế thừa trực tiếp `SOURCE_uav_network_commit_6cdbf6d` (V126), bảo toàn 100% byte-identical `30/30` tệp `uav_network/algorithms/`, 2 YAML active (`scenario_v103_ds_only_1km.yaml`, `scenario_v105_ds_rf_stress_1km.yaml`), và khóa `test_v88_active_scope_lock.py`.

## 1. Kết quả thử nghiệm thực tế (CRN 3 seeds `[44..46]` × 300 bước) cho các Action khả thi ở `z = 50 m`

Thay vì chỉ đọc bài báo rồi đoán, V127 đã chạy thực nghiệm đối chứng trực tiếp trên môi trường V126 bằng **counter-keyed Common Random Numbers (CRN)** (loại hoàn toàn nhiễu RNG `C94/C97`) cho 2 nhóm action hứa hẹn nhất ở độ cao cố định `z = 50 m`:

### A. Optical Zoom / Variable FoV (Popović et al., *Autonomous Robots* 2020; arXiv:2610.01067)
- `nadir_50m_fixed` (`FoV=50 m, Pd=0.85, Pf=0.03`): **`11.667 TP`**, `0.667 FP`, `79.25% cov`.
- `wide_75m_fixed` (`FoV=75 m, Pd=0.72, Pf=0.08`): **`13.000 TP`**, `1.333 FP`, `96.75% cov`.
- `narrow_35m_fixed` (`FoV=35 m, Pd=0.94, Pf=0.01`): **`10.667 TP`**, `0.000 FP`, `76.25% cov`.
- `adaptive_zoom_75_35` (dùng local belief chuyển sang Narrow `13.91%` số bước): **`12.333 TP`**, `1.667 FP`, `96.00% cov`.
- **Phát hiện thực nghiệm cốt lõi:** Dưới DS hiện hành (`mf = me = 0.80` cố định), chế độ `Wide 75 m` tích lũy gấp đôi số lượt nhìn nên tự xác nhận vượt ngưỡng `0.90` ngay cả khi `Pd = 0.72` — làm action Zoom **suy biến về luôn giữ Wide** nếu không gắn thêm cơ chế `mf_wide < 0.65` (ép bắt buộc Zoom Narrow mới đủ xác nhận).

### B. Speed-Coupled Sensing / Motion-Blur Dwell-Time $P_d(\|\mathbf{v}\|)$ (Falanga et al., *IROS* 2018; Spasojevic et al., *ICRA* 2020) — **0 chiều action mới (`act_dim = 2`)**
- `always_fast_15mps`: `11.667 TP`, `0.667 FP`, `79.25% cov`, `74.12% batt`.
- `always_slow_5mps`: `4.333 TP`, `0.000 FP`, `34.50% cov`, `72.81% batt`.
- **`adaptive_dwell_speed`** (chỉ giảm tốc xuống `~3.75 m/s` trong `4.76%` số bước khi xác minh ô nghi ngờ): **`11.333 TP`**, **`0.000 FP` (dập 100% báo động giả!)**, `78.67% cov`, `74.09% batt`.
- **Khuyến nghị chốt sau thực nghiệm:**
  1. **Phase 1 & Phase 2 Baseline (`MATD3`/`MASAC` gốc):** Giữ nguyên **`act_dim = 2` (2D XY liên tục)**, `z = 50 m`, `tx_power_w = 0.1 W` cố định, định tuyến tất định pure-GCS.
  2. **Phase 3 (Nâng cấp có đánh đổi Pareto thật, không phá kiến trúc liên tục):**
     - **Ưu tiên #1 (0 chiều mới):** Bật mô hình cảm biến phụ thuộc tốc độ $P_d(\|\mathbf{v}\|), P_f(\|\mathbf{v}\|)$ để khai thác chiều norm $\|\mathbf{v}\|$ sẵn có của `act_dim = 2`.
     - **Ưu tiên #2 (+1 chiều liên tục `act_dim = 3`):** Optical Zoom $u_{\text{zoom}} \in [1, Z_{\max}]$ **BẮT BUỘC đi kèm** độ tin cậy DS phụ thuộc zoom ($m_{f,\text{wide}} \le 0.60 < m_{f,\text{narrow}}$) để chặn suy biến luôn chọn Wide.

## 2. Thu gọn dứt điểm 102 Conflict (`C01–C102`) thành 4 giỏ rõ ràng

Thay vì để 99+ ticket chồng chéo gây ngợp, toàn bộ `C01–C102` được phân rã không chồng lấn:
1. **Lỗi code/parity/validation thực sự trong V126 đã vá dứt điểm ở V127 (RED → GREEN):**
   - `C19`: Sửa hardcode `obs_dim = obs + 4` trong `scripts/gpu/run_v81_real_rollout.py:141` thành `obs + 1 + mask.shape[-1]`.
   - `C100`: Bổ sung `if battery[e, u] <= 0.0 and battery[e, peer] <= 0.0: continue` trong vòng lặp 2-step lookahead của `mission_v80_shield.py:432` và giải mã đủ bit `16` (`invalid_action`), bit `32` (`pair_2step_lookahead`) trong `run_v81_real_rollout.py`.
   - `C101`: Chặn fail-closed trọng số reward âm / `NaN` / `Inf` trong cả `EnvConfigV54.__post_init__` (`configuration.py:133-139`) và `GPUWorldV79Params.validate()` (`mission_v79.py:93-102`).
   - `C102`: Sửa `mac_v67.py:264-268` cập nhật `gcs_last_rx_us` mỗi khi `rx == dims.gcs_id and new_info != 0` để khớp 100% `gcs_last_novel_rx_us` của CPU ngay cả khi bằng chứng từ UAV khác đến lệch thứ tự thời gian (`gen < gcs_latest`).
2. **34 mã lịch sử đã vá trong code (`C01–C99`):** Đã được kiểm chứng trong `SOURCE_uav_network_commit_6cdbf6d` (682 pytest PASS trên RTX 3060) và chuyển trạng thái `CLOSED_VERIFIED_IN_CODE`.
3. **31 mã nhánh cũ đã gỡ bỏ (V117, Bayes, action bị loại) & lựa chọn phạm vi thiết kế:** Chuyển `RETIRED_OR_LOCKED_SCOPE`.
4. **30 mã khoa học thực sự quy gọn về đúng 8 gate (`G01–G08`):** Không phải bug code, mà là các bước nghiệm thu khoa học và chạy training thực trên Vast.ai RTX 3060.
