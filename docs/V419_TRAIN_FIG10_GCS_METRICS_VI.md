# V419 — 6 training metrics: 4 Zhang/GCS + Matured PDR + GCS E2E Delay

**Phạm vi:** MATD3/MASAC, Warp Neighbor82, reward `gcs_c3_strict_v401`, 6 UAV,
15 mục tiêu, DS 20×20 = 400 ô. Không đổi physics, reward, thuật toán,
horizon hay GCS confirmation. Chỉ thu thập metrics của **training rollouts**;
đây không phải held-out validation/test, không chứng minh hội tụ.

## Công thức và vị trí đo

Mỗi episode hoàn thành `e` dài `T_e` step; `C` là 400 ô DS; ground truth
chỉ được dùng để chấm điểm trong mô phỏng, không cấp cho Actor/Critic.

| Hình 10 | Trường JSONL | Định nghĩa tại thời điểm kết thúc (trước reset) | Nguồn |
|---|---|---|---|
| (a) Mean episode reward | `episode_return` | `R_e = sum_{t=1..T_e} r_{e,t}` | Môi trường/V419 reward, **không** là mean-step reward `rew` |
| (b) Number of targets found (biến thể V419) | `gcs_true_targets` | `sum_{c in C} 1[truth(c) & gcs_tp_active(c)]` | **GCS** receiver; `gcs_tp_active` với unlatch hoặc `gcs_tp` không unlatch |
| (c) Uncertainty (biến thể V419) | `gcs_uncertainty_sum` | `sum_{c in C} m_GCS^T(U,c)`, **tổng**, không chia 400 | **GCS** receiver=6, DS fusion FP32 như reward C3 |
| (d) Safety violations (biến thể V419) | `safety_uav_step_events` | `sum_{t=1..T_e} [collision_uav_events(t) + oob_uav_events(t)]` | Trạng thái UAV và vi phạm hình học, không phải tại GCS |

## Hai network-convergence metrics bổ sung (đã tích hợp)

**(e) GCS matured PDR (%).** Chỉ tính các completed episode có
`cohort_invalid = false`, `offered > 0` và **không còn gói pending TTL**.
Việc xác định pending giống bộ đọc nguồn V381/V414: số positive-seq cohort
chưa hết hạn, cộng số positive-seq cohort đã hết hạn nhưng vẫn có bản sao
DATA sống trong hàng đợi/in-flight (source/relay). Khi offered=0 hoặc cohort
invalid/unmatured, PDR của episode là `null`, **không phải 0%**.

`PDR_e = 100 * received_unique_gcs_DATA_e / offered_unique_gcs_DATA_e`.

Cửa sổ episodes W lấy **tổng gói**, không lấy trung bình PDR từng episode:

`PDR_W = 100 * sum_{e in valid_matured(W)} received_e / sum_{e in valid_matured(W)} offered_e`.

**(f) GCS mean End-to-End Delay (ms).** Từ counter tích lũy microseconds
`stats_gcs_delivery_delay_us_v312` của gói DATA duy nhất đến GCS.
**Mẫu số là `stats_gcs` (số unique DATA arrival thực sự tại GCS),**
không phải `pdr_gcs_received` (chỉ đếm những gói đến đúng TTL).
Đây là điểm phải phân biệt khi gói đến sau TTL nhưng GCS vẫn nhận.
Chỉ tính trên episode có cohort `valid` và **ít nhất một DATA đến GCS**;
những episode chưa mature vẫn được tính delay của DATA đã *thực sự nhận*.

`Delay_e (ms) = total_unique_GCS_arrival_delay_us_e / (1000 * unique_GCS_arrivals_e)`.

Cửa sổ W tính theo **số gói được nhận**, không lấy mean các delay trung bình:

`Delay_W (ms) = sum_{e in valid(W),unique_arrivals_e>0} delay_sum_us_e / (1000 * sum_{e in valid(W),unique_arrivals_e>0} unique_arrivals_e)`.

Nếu không có DATA được nhận hợp lệ, ghi `null / N/A`; không giả 0 ms.
Chỉ số đo từ lúc tạo DATA đến khi GCS nhận, gồm queuing/backoff,
MAC/PHY, các chặng và retry trong mô phỏng. Nếu bộ đếm cohort bị đánh dấu
invalid, episode không đóng góp vào cả PDR lẫn Delay.

Hai metrics mạng đo **hiệu năng DATA**; không đồng nghĩa số target confirmed.
Matured PDR cao nhưng số offered rất thấp không phải bằng chứng truyền thông
tốt: luôn báo `matured_valid_offered`, `matured_valid_received`,
`matured_valid_episodes`, `unmatured_episodes`, `invalid_cohort_episodes`,
`pending_packets_at_cutoff`, `valid_delivered_data`.

Các trường lưu trong `fig10_training_episodes.jsonl`: `gcs_data_offered`,
`gcs_data_received`, `gcs_data_unique_arrivals`, `gcs_data_delay_sum_us`, `gcs_pending_cohorts`,
`gcs_cohort_valid`, `gcs_cohort_matured`, `gcs_matured_pdr_pct`,
`gcs_e2e_delay_ms`. Hai chỉ số tổng hợp trong `fig10_training_windows.jsonl`
có tên `mean_gcs_matured_pdr_pct`, `mean_gcs_e2e_delay_ms`.

**Tính tương thích checkpoint:** Schema metrics v2 thêm `network_stage` int64;
full-session checkpoint theo mã mới sẽ khôi phục cả các snapshot mạng chưa
flush. Checkpoint metrics schema v1 cũ bị từ chối để tránh khôi phục nhầm
một lịch sử không có network metrics. Các file raw JSONL lịch sử từ run cũ
không thể tự có số liệu mạng trước đây.

Báo cáo riêng `collision_uav_step_events` và `oob_uav_step_events` để không
nhầm số sự kiện vi phạm cấp UAV-step với số va chạm vật lý hay sự kiện cặp UAV
trong Zhang. Blackout RF **không** tự động là va chạm/vùng cấm bay.

`gcs_true_targets` là **true positives tại GCS**, không phải số ô có belief
vượt ngưỡng bất kể đúng/sai như Zhang Eq.(18). `gcs_uncertainty_sum` đo trên
400 ô, bao gồm các ô thuộc khu vực 20×20; khoảng giá trị 0..400. Khi GCS
không có evidence, m(U)=1. Mục tiêu là 0..15. Cả hai metric là snapshot
trước reset; episode return và safety events được cộng dồn từ đầu episode.

**GCS DS:** kernel đọc lại GCS receiver=6 bằng `_fuse_uq88_fp32_v404`, tại
`episode_step` cuối, dùng `logmf`, `ds_aoi_eta`, `static_raw_count`, MAX fusion
`zhang_max_fusion_v364` đúng theo kịch bản. Không dùng cột `team_u_prev`,
không dùng `gcs_information_gain` và không dùng trạng thái sau reset.

## Luồng kỹ thuật

1. Runner khởi tạo bộ quan sát `Fig10PreResetCapture` bên ngoài mã nguồn
   Warp bất biến. Bộ này gắn vào `world.auto_reset_gpu`: tính GCS TP và
   uncertainty, các counter PDR/E2E và trạng thái TTL **trước** khi gọi đúng
   hàm auto-reset cũ; không thay đổi world
   state, reward hoặc actions. Không dùng host-side `done.any().item()` ở mỗi step.
2. `TrainingFig10Metrics.observe` cộng `reward`, `collision_uav_events` và
   `oob_uav_events` theo world, kể cả warmup; tại `done=1` lưu snapshot
   `T_e`, `R_e`, `TP_GCS`, `U_GCS` và safety. Sau đó đặt bộ cộng dồn world
   vừa kết thúc về 0; các world còn sống giữ nguyên.
3. Mỗi `--log-interval` vector steps, chuyển hai staging tensors lên CPU
   (float32 cho 4 metrics Zhang; **int64** cho gói và delay microseconds),
   ghi **từng completed episode** vào `fig10_training_episodes.jsonl` và
   trung bình window (không giả 0 khi không có completed episode) vào
   `fig10_training_windows.jsonl`. Window 25 vector steps **khác** với
   cửa sổ 1000 completed episodes mà paper Zhang dùng để vẽ. Có thể gom lại
   raw episode records để vẽ X = completed episodes, không nhầm X là vector steps.
4. Full-session checkpoint bao gồm cả unfinished episode accumulators và
   staging rows. Khi exact resume tại step S, các JSONL rows có step > S
   bị loại bỏ và tái dựng, tránh ghi trùng. Khuyến nghị resume trong **cùng
   checkpoint-dir**, giữ `--log-interval` không đổi. Nên bật checkpoint định
   kỳ để có khả năng phục hồi khi GPU thuê bị gián đoạn.

## Ví dụ chạy

```bash
cd /home/aduy/Documents/NCKH/UAV_V419_RTB_VALIDATION_20261215
/home/aduy/miniconda3/bin/python scripts/v419_train_only_utd4.py \
  --algo matd3 --outer-steps 200 --dry-run

# Khi có máy GPU được xác minh đã đủ VRAM, chọn tổng steps thực nghiệm:
/home/aduy/miniconda3/bin/python scripts/v419_train_only_utd4.py \
  --algo matd3 --outer-steps 2000 --device cuda:0 \
  --log-interval 25 --checkpoint-interval 1000 \
  --save-full-checkpoint
```

`--outer-steps 2000` chỉ là ví dụ, **không** đồng nghĩa 20.000 completed episodes.
Profile cố định E1024/B2048/R1M/UTD4/Tau0.01, tắt evaluation và test.
Replay thực tế là 1.000.448 transitions do làm tròn theo E1024.

**Đã kiểm tra:** CPU real-Warp E2/H3 MATD3 và MASAC, thống kê cả các window
không có episode hoàn thành, source lock 631 file. Không tuyên bố GPU parity.
