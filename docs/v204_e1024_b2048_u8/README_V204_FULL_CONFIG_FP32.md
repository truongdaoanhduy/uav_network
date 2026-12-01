# V204 — Kaggle T4 ×2, E1024 / B2048 / U8 / Replay 500k, FP32

**Thay đổi duy nhất về ngân sách so với profile V203 trước:** `batch_size=2048` (thay 4096) và `updates_per_step=8` (thay 4). Giữ `envs=1024`, `replay_capacity=524288` (đúng dạng Replay "500k" chia hết cho E1024), `learning_starts=131072`, `seed=44`, **FULL FP32** và hai action XY. Tham số MATD3/MASAC canonical, kịch bản V157, network, shield và reward **không chỉnh sửa**.

## Cấu hình chính xác

| Mục | Giá trị |
|---|---|
| GPU world | `cuda:0` |
| GPU learner + Replay | `cuda:1` |
| Num envs E | `1024` |
| Batch B | `2048` |
| U updates/vector step | `8` |
| Replay R joint transitions | `524288` (512 vector steps tương đương, 0.512 × H1000) |
| Replay backend | `cuda_compact_fp32` |
| Matrix precision | `highest` FP32, **không AMP FP16/BF16**, không TF32 |
| Replay VRAM ring (đã tính từ code) | `~7.36 GiB` trên GPU1, chưa cộng learner/optimizer |
| Warmup | `131072` transitions |
| Train | `11000` episodes pilot; tùy chọn `20000` episodes |
| Snapshot bank | `1000` vector steps (11k), `2000` (20k) |
| Val/Test | held-out Val100/chkpt; Test1000 chỉ actor best |
| Baseline | 4 run: `matd3_independent`, `matd3_shared`, `masac_independent`, `masac_shared` |

## Giữ nguyên cả ngân sách sample nhưng tăng lần update so với V203

- V203: `E1024/B4096/U4`: `U*B/E = 16` sample exposures/collected transition, `U/E = 0.00390625` optimizer updates/collected transition.
- **V204 yêu cầu:** `E1024/B2048/U8`: `U*B/E = 16` (không đổi), `U/E = 0.0078125` (**gấp đôi số lần cập nhật optimizer**). Có thể chậm hơn hoặc khác hội tụ, không được tuyên bố tăng tốc/tăng accuracy khi chưa train.
- Theo số liệu RTX3060 1 update synthetic FP32 BMM: MATD3 B2048 ~30.912ms, B4096 ~45.812ms; MASAC B2048 ~46.793ms, B4096 ~84.206ms. Do **8 lần update** thay vì 4, tổng learner update theo mỗi vector step có thể tốn hơn V203. Không sử dụng các số đó để dự đoán chính xác thời gian Kaggle.

## Lệnh tạo 4 kế hoạch không chạy train

```bash
# Từ thư mục FULL_SOURCE_V204
python scripts/gpu/v204_kaggle_fp32_e1024_b2048_u8.py --episodes 11000
python scripts/gpu/v204_kaggle_fp32_e1024_b2048_u8.py --episodes 20000
```

4 lệnh được in ra màn hình và lưu `reports/v204_config/...json` (không truyền `--execute` = DRY RUN). Lệnh cụ thể MATD3 Independent:

```bash
python scripts/gpu/v176_deferred_launch.py \
  --algorithm matd3 \
  --gpu-mode dual --v196-fast-t4-profile --v196-batched-critics \
  --v199-independent-bmm --v200-flex-baseline \
  --envs 1024 --batch-size 2048 \
  --v200-updates-per-step 8 \
  --v200-replay-capacity 524288 \
  --replay-backend cuda_compact_fp32 \
  --fp32-matmul-precision highest \
  --v200-snapshot-stride 1000 --episodes 11000 --seed 44
```

Bốn nhánh chỉ khác `--algorithm matd3`/`masac` và `--v199-independent-bmm`/`--parameter-sharing`. Để thực sự train, sau khi kiểm tra 2 T4 và credentials, **thêm `--execute`** vào cuối đúng một lệnh. Chạy tuần tự, không đẩy cả bốn vào 2 GPU cùng lúc.

## Replay 500k có đúng không?

`500000 / 1024 = 488.28125`, không nguyên số vector steps. Ring `CudaCompactReplay` yêu cầu capacity chia hết E. `R=524288 = 1024*512` là cấu hình ~500k đã dùng trước đó, **không phải đúng 500000**. Nếu cần dung lượng 500000 chính xác, phải sửa lại giao thức ring; V204 cố ý không làm vậy vì user muốn baseline ổn định.

## Giới hạn và bằng chứng

- Test GPU thật **Vast RTX 3060 12GiB**, 4 nhánh E1024/B2048/U8, 18 vector steps, 18432 transitions và 120 optimizer updates/nhánh: PASS với Replay FP32. Smoke dùng `R262144` để đủ VRAM trên một RTX 3060 (khác Kaggle R524288), không phải run Kaggle và chưa có Val100.
- Trên Kaggle 2×T4 (mỗi GPU 16GiB) chưa thực thi full 11k/20k. Ring R524288 FP32 ~7.36GiB, giữ 4GiB reserve learner. Real GPU peak và wall-clock cần đo trên Kaggle.
- `U8` là **tỷ lệ optimizer update**, không tạo một thuật toán mới; bản gốc loss MATD3/MASAC nguyên vẹn. `U8` không đảm bảo cải thiện reward hay độ ổn định; có thể overfit/critic divergence, nên theo dõi Val100, critic_loss, actor_loss, alpha, raw action saturation, shield cost, Delivery/Coverage/Return.
- User đang pilot một seed 44; chưa đủ để tuyên bố statistically significant superiority Shared vs Independent hoặc hiệu quả do Replay.
- Bộ full pytest, checksum manifest, policy, code và kế hoạch 11k/20k được kiểm định và kèm trong gói full source evidence.
