# V419: Top-20 training checkpoints CHỈ để chọn Best (không xuất hiện trong plot W&B)

## Đã triển khai — độc lập với Actor150

**Bộ A — Actor150, plot convergence:** tạo Actor-only snapshots tại các
**vector steps 0, 150, 300, 450, ... và bước cuối**. Sau training, mỗi
snapshot chạy deterministic **Val100** trên cùng bộ validation seed. Chỉ
`deferred_val100_test1000/validation_snapshots.jsonl` là nguồn W&B plots.

**Bộ B — Top-20 theo training:** mỗi `--log-interval` (mặc định 25 vector
steps), hệ thống xem xét cửa sổ các **completed training episodes** để đánh
giá 6 metrics đã chốt. Cửa sổ phải có ít nhất `--top20-min-episodes` (mặc
định 8). Chỉ lưu **Actor-only** nếu ứng viên đạt Top20; khi đủ 20, ứng viên
tốt hơn sẽ thay cái thấp điểm. Giới hạn **20 file Actor** trong
`top20_bank/`, SHA256/manifest. Những snapshot Top20 có thể ở bất cứ step
nào kết thúc log window (25,50,75...) chứ KHÔNG nhất thiết chia hết 150.

**Bộ C — Rolling full-session checkpoint:** vẫn độc lập, dùng cho exact
resume, tùy `--checkpoint-interval`; gồm Replay, Agent/optimizers,
Warp/RNG, bộ đếm training và cả bytes của những Top20 Actor đang thắng.
Không nhầm Top20 Actor-only với 20 full-session checkpoints (rất lớn).

## Chấm điểm Top20 từ 6 metrics (quy tắc công khai)

Xét một logging window (w) có (K_w >= 8) completed episodes trong
cấu hình mặc định. Điểm được xếp **lexicographic, mission-first**:

1. `mean_gcs_true_targets` **cao hơn tốt hơn**;
2. `mean_safety_uav_step_events` **thấp hơn tốt hơn**;
3. `mean_gcs_uncertainty_sum` **thấp hơn tốt hơn**;
4. `mean_gcs_matured_pdr_pct` **cao hơn tốt hơn** (đủ cohort hợp lệ);
5. `mean_gcs_e2e_delay_ms` **thấp hơn tốt hơn** (gói GCS thực nhận);
6. `mean_episode_return` **cao hơn tốt hơn**; nếu hòa hoàn toàn ưu tiên
   checkpoint trước đó.

Đây là **thứ tự ưu tiên**, không phải cộng các metric có đơn vị khác nhau
thành một số tùy tiện. Nếu Matured PDR hoặc E2E Delay `N/A`, thứ hạng
thành phần đó **thấp hơn một giá trị có quan sát**, không được giả `N/A=0`
đặc biệt đối với Delay. Cách xếp ưu tiên mission có nghĩa một thay đổi rất
nhỏ ở `gcs_true_targets` có thể quyết định trước PDR/Delay; nó KHÔNG được
coi là một thước đo hiệu năng mạng toàn diện. Nhiều metrics vẫn được lưu
cùng mỗi ứng viên để kiểm toán.

**Giới hạn quan trọng:** Top20 phản ánh *training rollouts có exploration*,
không phải deterministic validation. Vì vậy **KHÔNG chọn final best trực
tiếp theo Top20 training rank**: Top20 chỉ tạo danh sách ứng viên cho
validation, tránh dùng training để chọn model cuối.

## Deferred Val100 / held-out Test1000 — không trộn biểu đồ

- Actor150 `actor_bank/`: deterministic Val100 từng snapshot, đưa ra
  `validation_snapshots.jsonl` — **nguồn DUY NHẤT của W&B convergence plots**.
- Top20 `top20_bank/`: Val100 trên **cùng seed bank**, nhưng chỉ những
  checkpoint chưa trùng step Actor150 mới được đánh giá thêm. Kết quả vào
  `validation_top20_candidates.jsonl` — **CHỈ chọn best, KHÔNG vẽ**.
- Nếu cùng vector step đã có trong Actor150 thì không chạy Val100 lần thứ 2.
- **Chọn Best Actor:** xét *tất cả* Val100 của Actor150 và Top20 không trùng
  trên cùng data validation. Thứ tự rank validation: TP GCS cao, false
  positives thấp, safety thấp, DS uncertainty thấp, matured PDR cao,
  E2E delay thấp, episode return cao; hòa ưu tiên step sớm.
- **Held-out Test1000:** chỉ đánh giá **1 Actor thắng chung** trên seed-bank
  độc lập. Không dùng test để chọn lại best, không test cả Top20.
- Seed: Train44, Val `1000000044`, Test `2000000044`.

## W&B Online: CHỈ biểu đồ Actor150, không console/raw logs

Đã thêm **script tải lên tự nguyện**:

```bash
# Kiểm tra local data (KHÔNG tạo W&B run):
python scripts/v419_wandb_actor150_plots_only.py \
  --bank-dir outputs/v419_train_only/matd3_seed44/actor_bank --dry-run

# Cần cài wandb và đăng nhập/đặt API key, CHỈ sau khi Val100 đã xong:
python scripts/v419_wandb_actor150_plots_only.py \
  --bank-dir outputs/v419_train_only/matd3_seed44/actor_bank \
  --project uav-v419 --run-name matd3-seed44-val150
```

Script chỉ đọc `actor_bank` và `validation_snapshots.jsonl`, khóa stride=150,
kiểm tra đủ **100 episodes/snapshot**, SHA256 và consistency raw records.
Mỗi `run.log` chỉ gửi các **six numeric scalars** kèm vector step, tự vẽ
thành plot trên W&B; tuyệt đối không mở `validation_top20_candidates.jsonl`.
Tắt W&B console capture, code/Git capture, hệ thống metrics và job artifact
qua SDK settings. W&B vẫn tự lưu thông tin kỹ thuật tối thiểu cần để hiển
thị plot — không phải tuyên bố tuyệt đối *không có metadata/SDK logs*.

**Trạng thái tích hợp:** W&B SDK / auth / upload online chưa được kích hoạt
trên máy trong lần kiểm toán CPU này. Script là optional, không tự upload,
không chạy khi training/eval nếu người dùng không chủ động gọi.

## Full checkpoint resume, disk budget và số lượng validation

Top20 `state_dict` (được đóng vào *rolling full-session checkpoint*) lưu
cả **bytes SHA-verified của tối đa 20 Actor winners** (~0,38 MB/Actor MATD3
CPU test, khoảng 7–8 MB nếu đủ 20). Khi resume từ checkpoint cũ hơn, phục
hồi đúng Top20 của step đó **kể cả những winners đã bị loại về sau**, các
file quá thời điểm checkpoint được đặt trong `orphaned_after_resume_*` để
không mất chứng cứ. Main Top20 bank vẫn có tối đa 20 Actor files.

Nếu không có >=8 completed episodes trong một window, không sinh ứng viên
Top20 ở window đó. Với run ngắn Top20 có thể ít hơn 20, kể cả bằng 0;
điều này không ngăn Actor150 validation và Test1000.

Ví dụ 20.000 vector steps, E1024:

- Actor150: **135 snapshots** (gồm step0 và step20000 cuối).
- Top20: tối đa **20 ứng viên** xếp theo training (một số có thể trùng Actor150).
- Val100: **13.500 episodes cho Actor150**, cộng **0–2.000** validation
  episodes cho các ứng viên Top20 **không trùng** (tối đa 15.500).
- Test: **1.000 episodes** cho best duy nhất.

Những con số là phép tính theo lịch, **không phải** GPU training/evaluation
đã hoàn thành. Chi phí nén/đẩy log lên Hugging Face chưa thuộc luồng này.

## Thư mục kết quả

```text
outputs/v419_train_only/matd3_seed44/
  actor_bank/              # 135 Actor150 snapshots, nguồn cho W&B plot
    manifest.json
    actor_step00000000.pt
    actor_step00000150.pt
    ...
  top20_bank/              # Tối đa 20 Actor training candidates
    manifest.json          # 6 metrics, step, rank, SHA256, bytes
    top20_step00001275.pt
    ...
  matd3_seed44_latest_full_session.pt
  fig10_training_episodes.jsonl
  fig10_training_windows.jsonl
  deferred_val100_test1000/
    validation_snapshots.jsonl         # W&B PLOTS (CHỈ Actor150)
    validation_top20_candidates.jsonl # Best selection ONLY
    best_validation.json
    best_actor.pt
    heldout_test.json
    complete.json
```

## Validation về sửa mã và kiểm toán

Phần bổ sung chỉ thay đổi train-only orchestration, selection bank, snapshot
metadata và deferred evaluator; không sửa V419 locked world, RF/MAC, GCS
fusion, DS sensor hay reward. CPU smoke kiểm tra cả MATD3/MASAC, positive
Top20 selection, validation Top20 bị loại khỏi plot feed, bảng lựa chọn best,
full-session resume và integrity SHA256. Đừng dùng CPU smoke để khẳng định
convergence/quality trên GPU E1024.

## UPDATE: Unified W&B 3-section plots

The preferred W&B uploader is now `scripts/v419_wandb_three_sections.py`,
which gives **Training**, **Evaluation**, **Test** chart sections in one W&B
run and still excludes Top20 from convergence. The earlier
`scripts/v419_wandb_actor150_plots_only.py` remains as a legacy standalone
Actor150-only publisher. See
[`V419_WANDB_TRAINING_EVALUATION_TEST_3_SECTIONS_VI.md`](V419_WANDB_TRAINING_EVALUATION_TEST_3_SECTIONS_VI.md).
