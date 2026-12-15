# V419 — ONE W&B run, exactly 3 metric sections: Training / Evaluation / Test

## Nguyên tắc

- **Một W&B run cho mỗi experiment** (`algo=matd3/masac`, `seed=44`,
  mỗi experiment có `checkpoint_dir` khác nhau). Cả ba phase dùng cùng
  run ID được ghi trong `wandb_three_sections_run.json` (không có API key).
- W&B SDK nhóm chart theo metric prefixes `Training/`, `Evaluation/`,
  `Test/`, tất cả ở **cùng 1 run**.
- `Training/` là số liệu thực lúc học (khác Val100), upload định kỳ theo
  `--log-interval` mỗi 25 **vector steps** mặc định. Dùng vector step làm X.
  Lúc training đang chạy, số liệu lên W&B sau từng lần flush.
- `Evaluation/` là định kỳ **Actor150 snapshots** 0,150,300,...,final, mỗi
  Actor deterministic **Val100** cùng seed bank. Dùng snapshot step làm X.
  Nếu bật W&B trong evaluator, sau mỗi Actor150 Val100 hoàn tất, chart
  Evaluation được cập nhật ngay, không cần chờ xong Top20/Test1000.
- **Top-20 training-selected actor bank chỉ dùng để chọn Best Actor**: riêng
  `validation_top20_candidates.jsonl` không được đọc bởi W&B uploader.
- `Test/` là **Best Actor duy nhất** trên held-out **Test1000**; **chỉ 1
  checkpoint**, nên dashboard là summary KPI + histogram phân phối episode
  (đếm bins) chứ KHÔNG tạo đường hội tụ Test giả.
- Đúng yêu cầu **plot-only**: W&B chỉ nhận các numeric scalars và compressed
  histogram bins; tắt console capture, auto Git/code, job artifact và stats
  capture. Tuy nhiên, W&B vẫn lưu **metric history/metadata kỹ thuật tối
  thiểu** để render plots; đó không phải raw simulation JSONL.
- Không gọi `wandb.save`, `wandb.log_artifact`, upload zip/checkpoint/
  source code, `wandb.Table` hoặc gửi per-world raw episodes. Các log chẩn
  đoán forensic `.jsonl`/checkpoint vẫn ở local (HF archive là flow khác).
- **Không tự bật online** nếu chưa có API key/permission: explicit
  `--wandb-online`. Rehearsal có `--wandb-mode offline` hoặc `--offline`.

## Nên vẽ chart nào?

### 1. Training — online theo thời gian thực

| Tên chart | Đơn vị | Tình trạng |
|---|---|---|
| Episode Return (completed episodes) | reward/episode | ĐÃ CÓ |
| GCS True Confirmed Targets | targets (0..15) | ĐÃ CÓ |
| GCS DS Uncertainty | total m(U), 0..400 | ĐÃ CÓ |
| Safety UAV-step Violations | violations/episode | ĐÃ CÓ |
| GCS Matured Packet Delivery Ratio | % | ĐÃ CÓ, bỏ qua N/A |
| GCS End-to-End Delay | ms | ĐÃ CÓ, bỏ qua N/A |
| Critic Loss / Actor Loss | raw loss | ĐÃ CÓ |
| Q1, Q2, Bellman Target Q | critic value | ĐÃ CÓ khi learner báo |
| MASAC entropy_c / entropy_d / alpha_c / alpha_d | scalar | ĐÃ CÓ khi learner báo |
| SPS, Optimizer updates | transitions/s, number | ĐÃ CÓ |
| Completed episodes/window & total | episodes | ĐÃ CÓ |
| Matured offered/received, pending TTL, invalid cohorts | packet / episodes | ĐÃ CÓ |
| **Pre-tanh saturation, mean tanh derivative** | % / derivative | **CHƯA** có nguồn trong active learner metrics; yêu cầu instrumentation riêng |
| **Layerwise actor/critic gradient norms & zero-grad counts** | norms / % | **CHƯA** có nguồn trong active learner metrics; cần hook sau backward trước clip |

**Chú ý**: training six metrics lấy từ completed-episode windows, không là
Val100 deterministic. Cửa sổ không có completed episodes có thể không
xuất hiện điểm mean metrics. Để tránh diễn giải PDR giả, vẽ kèm
matured-offered/received counters và số episode hợp lệ.

### 2. Evaluation — đường convergence chỉ Actor150

| Chart | Ý nghĩa |
|---|---|
| Val100 Mean Episode Return | Điểm chất lượng policy deterministic |
| Val100 GCS Confirmed Targets | Hiệu quả tìm & giao thông tin đến GCS |
| Val100 GCS DS Uncertainty | Mức độ đầy đủ tri thức GCS |
| Val100 Safety Violations | Vi phạm an toàn trong Val100 |
| Val100 Matured PDR / E2E Delay | Mạng đầu-cuối, kiểm tra mẫu hợp lệ |
| Val100 GCS False Positive Cells | Tránh tối ưu target count bằng xác nhận nhầm |
| Matured cohorts / received / offered / pending | Biết điểm PDR/Delay có đủ dữ liệu không |

Tất cả X là `Evaluation/vector_step` (0,150,300...). KHÔNG vẽ Top20,
dù checkpoint Top20 có thể thắng Best. Top20 có journal riêng cho best.

### 3. Test — Best Actor only, 1000 held-out episodes

| Chart | Ý nghĩa |
|---|---|
| 6 scalar test KPI (reward/TP/uncertainty/safety/PDR/delay) | Kết quả trung bình cuối |
| GCS False Positive Cells | Số ô nhận định nhầm |
| Histogram of Episode Return | Phân phối độ ổn định nhiệm vụ |
| Histogram of Confirmed Targets | Xác suất/tần suất tìm được 0..15 |
| Histogram of GCS Uncertainty | Độ bất định qua các map |
| Histogram of Safety Violations | Nguy cơ theo từng episode |
| Histogram of Matured PDR | Chỉ episode trưởng thành/hợp lệ |
| Histogram of End-to-End Delay | Chỉ DATA nhận hợp lệ |
| Tested episode count / matured traffic counts | Chất lượng mẫu đánh giá |

Histograms được tính tại máy, upload duy nhất đếm bins và edges, KHÔNG
upload 1.000 per-world JSON records. Test ONLY dùng 1 Best SHA256 và bộ
Test1000 seed riêng. Histogram PDR/Delay bỏ N/A, không gán 0 giả.

## Training, rồi Val100 + Test1000, sau đó W&B

```bash
cd /home/aduy/Documents/NCKH/UAV_V419_RTB_VALIDATION_20261215

# Training: online plot-only (cần tài khoản/key W&B đã đăng nhập)
python scripts/v419_train_only_utd4.py \
  --algo matd3 --outer-steps 20000 --seed 44 \
  --actor-snapshot-every 150 --checkpoint-interval 1000 \
  --save-full-checkpoint --wandb-online --wandb-project uav-v419

# Sau training: deterministic Actor150 Val100 + Top20 selection-only Val100
# -> Best -> held-out Test1000 -> tự đồng bộ Evaluation/Test chung W&B run.
python scripts/v419_deferred_val100_test1000.py \
  --bank-dir outputs/v419_train_only/matd3_seed44/actor_bank \
  --device cuda:0 --eval-batch-envs 100 \
  --wandb-online --wandb-project uav-v419

# Nếu trước đó đã train mà chưa bật W&B hoặc muốn đồng bộ lại:
python scripts/v419_wandb_three_sections.py \
  --run-dir outputs/v419_train_only/matd3_seed44 --project uav-v419 --dry-run
python scripts/v419_wandb_three_sections.py \
  --run-dir outputs/v419_train_only/matd3_seed44 --project uav-v419
```

**Offline SDK rehearsal** (không kết nối tài khoản, không tải online):

```bash
python scripts/v419_train_only_utd4.py --algo matd3 --outer-steps 100 \
  --wandb-online --wandb-mode offline
python scripts/v419_wandb_three_sections.py \
  --run-dir outputs/v419_train_only/matd3_seed44 --offline
```

Mỗi lệnh production dùng đúng path đã chạy thật, tạo output khác nhau cho
MATD3 vs MASAC. `--outer-steps` là **vector steps**, không phải episodes.

## Ràng buộc / giới hạn và đã kiểm thử

- JSONL trên đĩa là dữ liệu nguồn; dashboard chỉ nhận số liệu đã thống kê.
- W&B `Training/`, `Evaluation/`, `Test/` được nhóm qua 1 slash.
- No online API call trong CPU tests; tests dùng W&B giả lập và SDK offline.
- Local state file `wandb_three_sections_run.json` giữ run ID, last training /
  validation step đã sync và cờ Test1000. Upload lại bỏ qua các điểm đã gửi.
- Nếu resume training từ rolling full-checkpoint cũ hơn last W&B training
  step đã sync, tạo W&B run ID mới và backfill local windows hợp lệ; không
  nối tiếp vào biểu đồ chứa dữ liệu của trajectory bị quay lui.
- **W&B online chưa được xác minh bằng tài khoản thực**, GPU E1024/Val100/
  Test1000 chưa chạy trong scope thay đổi này. CPU mock and W&B SDK offline
  tests do not certify remote delivery. Local run state tracks SDK-submitted
  records (not a guaranteed server-side acknowledgement). `wandb sync` may
  be needed if SDK worked offline or the machine lost connectivity.
- Xác thực SHA256 Actor150, đồng nhất 100 episodes mỗi snapshot, Test1000
  và best_actor SHA256 trước khi đưa dữ liệu Evaluation/Test lên W&B.
