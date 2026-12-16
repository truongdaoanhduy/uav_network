# V419: Actor150 → Paired Val100 → Best → Held-out Test1000

## Mục đích và trạng thái

Áp dụng cho **V419** frozen world, `MATD3` và `MASAC`; **không** sao chép
BenchMARL hay cấu hình/no-oracle FASTGRID cũ. Training vẫn E1024, B2048,
Replay requested 1M (allocated 1,000,448), UTD4, tau=0.01, strict FP32,
horizon1000, obs91D/action5+8, seed44. Reward/GCS/PHY/MAC **không đổi**.

Đã triển khai: actor snapshot mỗi **150 vector steps**, cộng snapshot bước 0
và bước cuối; ngân hàng ảnh chụp Actor-only (immutable + SHA256 + manifest);
**deferred** deterministic validation100 mỗi snapshot cùng seed-bank;
chọn best bằng validation, final held-out Test1000 chỉ trên best;
results raw per-world/summary JSON. Full-resume checkpoint được giữ **độc lập**.
**Mở rộng:** thêm Top20 ứng viên Actor-only từ 6 training metrics, chạy
Val100 để chọn best nhưng **KHÔNG đưa Top20 vào W&B convergence plots**.
Định nghĩa/biểu đồ và quản lý disk tại
[`V419_TOP20_TRAIN_SELECTION_ONLY_VI.md`](V419_TOP20_TRAIN_SELECTION_ONLY_VI.md).

Có W&B theo tùy chọn `--wandb-online`, với ba phần Training/Evaluation/Test.
Hugging Face được cấu hình riêng khi bật lưu log nén; xem hướng dẫn V420 hiện hành.

## Cách chạy

```bash
cd /path/to/uav_network
# Xem effective command, không chạy thật:
python scripts/v419_train_only_utd4.py \
  --algo matd3 --outer-steps 20000 --dry-run

# TRAINING (lưu actor sau 150 bước, full resume rolling mỗi 1000 bước)
python scripts/v419_train_only_utd4.py \
  --algo matd3 --outer-steps 20000 --seed 44 \
  --device cuda:0 --actor-snapshot-every 150 \
  --top20-min-episodes 8 \
  --checkpoint-interval 1000 --save-full-checkpoint

# Chỉ sau khi actor_bank/manifest.json complete=true:
python scripts/v419_deferred_val100_test1000.py \
  --bank-dir outputs/v419_train_only/matd3_seed44/actor_bank \
  --device cuda:0 --eval-batch-envs 100 --dry-run

# THỰC THI: Val100 của mọi Actor, chọn best, một Test1000 mới:
python scripts/v419_deferred_val100_test1000.py \
  --bank-dir outputs/v419_train_only/matd3_seed44/actor_bank \
  --device cuda:0 --eval-batch-envs 100
```

Thay `--algo masac` để chạy thí nghiệm MASAC. Nên lưu MATD3/MASAC trong
thư mục khác nhau; **không tái sử dụng** directory/manifest của run khác.
`--outer-steps 20000` là **20.000 vector steps**, **không** phải 20.000
completed training episodes. Nếu muốn 20.000 completed episodes, phải dùng
cơ chế dừng theo counter episode riêng (chưa được tích hợp trong preset).

## Snapshot: có gì và không có gì?

- `actor_bank/actor_step00000000.pt` (Actor trước khi học).
- `actor_bank/actor_step00000150.pt`, `...00000300.pt`, ...
- Snapshot **bước cuối** ngay cả khi không chia hết cho 150.
- `actor_bank/manifest.json`: schema, seed, algo, obs/action dims, tau,
  source SHA256, stride, step, transitions, optimizer updates, completed episodes,
  SHA256 và byte size cho từng file, `complete`.
- Snapshot chỉ lưu `actor_state` + metadata. **Không có Critic, optimizer,
  Replay, full Warp world, RNG**; không đủ để resume full training.
- `*_latest_full_session.pt` là rolling full checkpoint **bị ghi đè**;
  chứa Agent/optimizers/replay/Warp/RNG/logging, phục hồi bởi `--resume-from`.
  `--checkpoint-interval` không phải chu kỳ Actor snapshot.
- Khi resume từ checkpoint cũ hơn và bank chưa complete, Actor snapshots
  sau checkpoint được đưa vào `orphaned_after_resume_at_*` và tạo lại từ
  đúng trạng thái đã phục hồi. V420 tiếp tục checkpoint của bank đã complete
  trong một thư mục nhánh mới và giữ nguyên lịch sử phiên đã chốt.
- Chỉnh mã nguồn, hyperparameters (kể cả tau) hay scenario giữa các run
  có thể làm checkpoint full-session **không tương thích SHA contract**.

## Validation/Test chính xác

1. `manifest.complete` và toàn bộ snapshot SHA256 phải hợp lệ.
2. **Cùng 100 world seed-bank validation** cho tất cả snapshots, không
   cập nhật Actor/Critic, không sử dụng Replay Buffer: deterministic rollout
   horizon 1000, `auto_reset=False`, không drain TTL giả.
3. Một point/snapshot trên trục X `vector_step`: GCS true-confirmed targets,
   GCS false-positive, episode return, tổng GCS DS uncertainty, safety,
   TTL-matured GCS PDR và GCS E2E delay. PDR/Delay dùng pooled packet totals,
   không trung bình tỉ lệ per-world. Pending/invalid cohorts có thể tạo `null`.
4. Rank **đăng ký trước khi test**, thứ tự ưu tiên giảm dần: GCS TP,
   -GCS FP ever, -unsafe UAV-step violations, -GCS uncertainty, matured PDR
   (N/A dưới 0%), -E2E delay (N/A dưới giá trị đo được), episode return; cùng điểm ưu tiên snapshot sớm.
5. Chỉ Actor best được chạy held-out **1000 episodes**, trên bộ seed khác.
   Không dùng kết quả Test1000 để thay best. Ghi per-world raw JSON và
   tổng hợp; file test có thể đọc lại, không đánh giá lại nếu đã tồn tại và SHA
   best trùng khớp.
6. Validation journal có thể tiếp tục sau khi gián đoạn. Đối với Test1000,
   file chỉ được đánh dấu complete sau khi đủ 1.000 worlds hợp lệ.

Seed: training `44`; validation bank `1_000_000_044`; held-out test bank
`2_000_000_044`. Với batch eval 100, Val100 một batch 100 worlds;
Test1000 10 batch × 100 worlds. Các batch test dùng seed `base+10000*j`
(j=0..9), số `(batch_seed, local_world_index)` được ghi trong kết quả;
đây là seed-bank **cố định trước**, không lựa chọn theo thành tích.

## File sau deferred evaluation

```text
outputs/v419_train_only/matd3_seed44/
  actor_bank/
    manifest.json
    actor_step00000000.pt
    actor_step00000150.pt
    actor_step00000300.pt
    ...
  top20_bank/                 # Tối đa 20 Actor-only candidates, KHÔNG vẽ
    manifest.json
    top20_stepXXXXXXXX.pt
  deferred_val100_test1000/
    validation_snapshots.jsonl  # Mỗi Actor150 snapshot có 100 raw world results, W&B
    validation_top20_candidates.jsonl # Lựa chọn best ONLY, không W&B
    best_validation.json        # Quy tắc chọn, actor step, SHA256
    best_actor.pt               # Exact copy của Actor đã chọn
    heldout_test.json           # 1000 raw worlds, unique test seed
    complete.json               # Chỉ có sau khi đầy đủ và hợp lệ
```

## Số snapshot so với FASTGRID trước đây

Giả sử training thu `S` vector steps, stride150:

`N_snapshots = floor(S/150)+1+1[S % 150 != 0]`.

| So theo | V419 E1024 (stride150) | FASTGRID E4096 (stride100 cũ) |
|---|---:|---:|
| Transitions giữa 2 snapshots | **153.600** | **409.600** |
| Sau 10.000 vector steps | **68 snapshots** (gồm final) | **101 snapshots** |
| Cùng 20.480.000 transitions | **135 snapshots** (20.000 steps) | **51 snapshots** (5.000 steps) |
| Tổng Val100 cho 20.000 steps của V419 | **13.500 episodes** | Không áp dụng cùng steps |

Nếu muốn **mật độ snapshot theo transitions giống FASTGRID**, E1024
phải lưu mỗi 400 vector steps. V419 hiện được cấu hình **150** theo yêu cầu;
cấu hình FASTGRID cũ vẫn giữ **100** (không chỉnh sửa repository cũ).

Cùng **20.000 completed episodes** không có con số Actor snapshots cố định:
các episode kết thúc sớm ở những thời điểm khác nhau. Với thời lượng
lý tưởng không kết thúc sớm và horizon1000 (V419) so với horizon1500
(FASTGRID), số vector steps xấp xỉ `ceil(20000*H/E)`: V419 ~19.532;
FASTGRID ~7.325. Đây **chỉ là phép quy đổi giả định**, không phải kết quả
training đã thực hiện, và không bao gồm hiệu ứng reset động/budget stop.

## Giới hạn đã/không được xác minh

- CPU real-Warp smoke (2 worlds, horizon3) chạy MATD3 và MASAC end-to-end;
  đây là kiểm thử tính đúng của flow, **không phải** Val100/Test1000 thật.
- Chưa đo chi phí GPU/VRAM của 100 evaluation worlds với horizon1000,
  hoặc 10 batch held-out trên máy Vast; cần preflight và chạy thử trước.
- Snapshot 150 tăng D2H + disk I/O mỗi 150 vector steps; điều đó có thể
  làm throughput giảm trên GPU thuê. W&B hỗ trợ `--wandb-online`; phần lưu log nén HF theo hướng dẫn V420.

V420 ghi `eval_batch_envs`, các chunk và `seed_bank_id`. Chỉ so sánh ghép cặp các kết quả có cùng định danh bộ seed; resume với batch khác bị từ chối.
