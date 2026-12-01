# Cấu hình và lệnh thử Kaggle 12 giờ / Vast 1 GPU

## Lựa chọn khởi đầu

**Baseline seed44, PS/IP và MATD3/MASAC cùng config:** E=1024, B=2048, U=4, R=1024000, episodes=11000, snapshot stride=500, FP32 highest, LR=3e-4 constant. Đây là baseline nhanh để kiểm tra. Nếu quá tốn thời gian, thử U=2 ở một *experiment riêng* cho cả PS và IP, không trộn vào kết luận architecture. Trước khi chạy long 20k, test 11k có converge và full Val100/Test1000 chưa.

**Thử 20k:** E1024 B2048 U2 R1024000 episodes20000 stride500. Bộ nhớ vẫn vậy, nhiều transition hơn và ít SGD/transition hơn. Chưa có bằng chứng Return tương đương U4. Chọn theo ngân sách, không theo phát biểu FastTD3 trên bài toán humanoid khác.

**Thử E2048:** R1M giữ 500 vector steps gần nhất mỗi env; không có định lý off-policy buộc R/E≥H. Tuy nhiên nếu tăng E từ1024 lên2048 mà giữ U2, tỷ lệ update/transition chia đôi và gradient samples/transition cũng chia đôi; đây KHÔNG phải comparison chỉ riêng execution speed.

| E | B | U | R | Episodes | R/E | U/E | B*U/E | Mục đích |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1024 | 2048 | 4 | 1024000 | 11000 | 1000 | .00390625 | 8 | mốc tham chiếu |
| 1024 | 2048 | 2 | 1024000 | 20000 | 1000 | .001953125 | 4 | ablation U/data budget |
| 2048 | 1024 | 2 | 1024000 | 20000 | 500 | .0009765625 | 1 | ablation E/B/U |
| 2048 | 1024 | 2 | 524288 | 20000 | 256 | .0009765625 | 1 | pilot Vast3060 đã thử |

Replay lưu trực tiếp trên CUDA learner. **2 GPU Kaggle:** cuda:0 Warp world, cuda:1 compact replay FP16 + MATD3/MASAC. GPU1 phải đủ ~6.85 GiB replay + 4GiB conservative learner/headroom; 2×T4 16GB/card dự kiến fit nhưng CHƯA RUN trên T4, không gộp 2 VRAM thành 32GB. **1 GPU Vast:** RTX3060 12GB chạy R524288 (3.71GiB), không vượt preflight R1M. Đề xuất **24GB RTX3090/4090** khi cần R1M (6.85GiB + 5.5GiB reserve), nhưng 24GB chưa được đo thật.

### Mẫu lệnh 1 GPU Vast 24GB, trước tiên DRY RUN (không tính tiền)

    .venv/bin/python scripts/gpu/v176_deferred_launch.py \
      --algorithm matd3 --gpu-mode single --v196-fast-t4-profile \
      --v197-vast-1gpu --v200-flex-baseline --v200-replay-capacity 1024000 \
      --v196-batched-critics --v199-independent-bmm \
      --replay-backend cuda_compact_fp16 --envs 1024 --batch-size 2048 \
      --v200-updates-per-step 4 --episodes 11000 --v200-snapshot-stride 500 \
      --fp32-matmul-precision highest

### Mẫu lệnh 2 GPU Kaggle T4×2, cũng DRY RUN trước

    python scripts/gpu/v176_deferred_launch.py \
      --algorithm masac --gpu-mode dual --v196-fast-t4-profile \
      --v200-flex-baseline --v200-replay-capacity 1024000 \
      --v196-batched-critics --v199-independent-bmm \
      --replay-backend cuda_compact_fp16 --envs 1024 --batch-size 2048 \
      --v200-updates-per-step 4 --episodes 11000 --v200-snapshot-stride 500 \
      --fp32-matmul-precision highest

Dùng **shared actor**: thay duy nhất --v199-independent-bmm bằng --parameter-sharing. Cùng seed44 và các điều kiện. Đổi MATD3/MASAC bằng --algorithm tương ứng. Cho 20k/U2 thay --episodes 20000 --v200-updates-per-step 2. Khi đã có T4 runtime & credentials: thêm --execute để chạy thật; không thêm --execute nếu chỉ muốn xem execution plan.

**Không có token để thử offline:** thêm --offline-ok --no-strict-hf --execute; cần lưu ZIP artifacts ra /kaggle/working trước timeout, offline W&B/HF không upload. Nếu W&B/HF online, cấp WANDB_API_KEY và HF_TOKEN qua secrets, đừng hardcode vào source hay phát tán ZIP.

## Tính thời gian thực, không đoán

Kaggle Notebook official docs: session CPU/GPU tối đa 12 giờ, lựa chọn T4×2. Không có số đo thực T4 trong V200, vì vậy dự báo MASAC 3.5h, speedup 2.5× hoặc 20k hoàn thành dưới12h là CHƯA KIỂM CHỨNG. Dùng 200–500 vector steps đủ sau warmup để đo thời gian/step & learner updates; cộng thời gian Val100 * số checkpoints + Test1000 + overhead logs/IO, thêm 15–20% margin. Với 11k/E1024/H1000, upper-cap steps ~11000, s100 cho ~111 snapshots, s500 ~23. Với 20k upper-cap ~20000, s500 ~43; manifest sau train mới là số thật. Snapshot stride là budget thiết kế, phải dùng giống nhau PS/IP.

**Những gì KHÔNG áp dụng vì chưa kiểm chứng:** bỏ overflow guard, bỏ reward/done copy trước auto reset, gộp 12 Adam vào 2 fused Adam, dual CUDA streams, torch.compile; không tự nhiên +2×–2.5× và không bảo đảm cùng gradient/return. BF16/TensorFloat32 không native trên Tesla T4 sm75, dùng FP32 highest. RTX3060 có BF16 nhưng baseline chọn FP32 để đo dễ tái lập. Replay FP16 có thể làm tròn tin cậy DS sát 0/1: không gọi nó full-end-to-end FP32.
