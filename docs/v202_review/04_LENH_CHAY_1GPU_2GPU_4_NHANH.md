# Chạy 4 baseline bằng Kaggle 2×T4 hoặc Vast 1 GPU — hướng dẫn chi tiết

Các lệnh dưới đây được sinh trực tiếp từ **parser của full source**, không phải shell flags tự đoán. Khi chạy generator, các file `*_plans.json` cung cấp **4 lệnh** MATD3/MASAC × Independent/Shared và training command thật.

## Bước 1: kiểm tra CUDA, FP32, freeze

```bash
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
python -c 'import torch; print("torch",torch.__version__,"cuda",torch.cuda.device_count())'
python scripts/maintenance/verify_source_manifests.py --check
sha256sum research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml uav_network/algorithms/baselines/canonical_continuous.py
```

Phải kiểm tra T4 **2 GPU thật** trên Kaggle; `cuda:0` Warp, `cuda:1` learner + replay. **GPU VRAM không tự cộng**; 1 GPU thuê Vast thì dùng `cuda:0` cho cả hai.

## Bước 2: lựa chọn cấu hình chính xác FP32

| Nền tảng | E | B | U / vector step | R joint transitions | Actor stride 11k/20k | Replay GDDR | Dung lượng ring |
|---|---:|---:|---:|---:|---:|---|---:|
| Kaggle 2×T4 16GiB (đề xuất) | 512 | 2048 | 2 | 524288 | 2000/4000 | GPU1 | 7.354 GiB FP32 |
| Vast RTX3060 12GiB | 256 | 2048 | 1 | 262144 | 4000/8000 | GPU0 | 4.082 GiB FP32 |
| Vast 3090/4090 24GiB | 1024 | 2048 | 4 | 1024000 | 1000/2000 | GPU0 | 13.592 GiB FP32 |
| Kaggle 2×T4 thí nghiệm **lưu FP16** | 1024 | 2048 | 4 | 1024000 | 1000/2000 | GPU1 | 6.852 GiB FP16 |

Tất cả công thức giữ **U×B/E=8 samples/replay transition** (sau warmup), nhưng duration khi E thấp có thể dài hơn. Khả năng fit là **preflight dự toán**, không có bằng chứng đủ 12h Kaggle hay peak E2E cho cả 4 thuật toán; phải chạy 1 seed pilot và kiểm tra memory thật.

## Bước 3: xuất 4 plan thành JSON; KHÔNG chạy train

```bash
python scripts/gpu/v202_budget_matrix.py --episodes 11000
python scripts/gpu/v202_four_way_pilot_plan.py --mode Kaggle_T4x2_FP32 --episodes 11000 --output /tmp/kaggle_11k_fp32.json
python scripts/gpu/v202_four_way_pilot_plan.py --mode Vast_RTX3060_12GiB_FP32 --episodes 11000 --output /tmp/vast_12g_11k_fp32.json
python scripts/gpu/v202_four_way_pilot_plan.py --mode Vast_RTX3090_4090_24GiB_FP32 --episodes 11000 --output /tmp/vast_24g_11k_fp32.json
```

Để so thí nghiệm lượng tử hoá quan sát (không phải strict FP32), dùng `--mode Kaggle_T4x2_FP16_storage_ablation`.

## Bước 4: lệnh chạy chuẩn cho Kaggle T4 2 GPU, seed44 (MATD3 Independent)

```bash
python scripts/gpu/v176_deferred_launch.py \
  --algorithm matd3 --gpu-mode dual \
  --v196-fast-t4-profile --v196-batched-critics \
  --v199-independent-bmm --v200-flex-baseline \
  --v200-replay-capacity 524288 --v200-updates-per-step 2 \
  --v200-snapshot-stride 2000 --episodes 11000 \
  --envs 512 --batch-size 2048 --replay-backend cuda_compact_fp32 \
  --fp32-matmul-precision highest --seed 44
```

Thay `--algorithm matd3` thành `masac` cho MASAC. **Thay** `--v199-independent-bmm` bằng `--parameter-sharing` cho Shared, **không dùng đồng thời**. 20k: đổi `--episodes 20000 --v200-snapshot-stride 4000`, khóa các yếu tố khác.

## Bước 5: chạy thật — chỉ sau khi đã kiểm tra plan và credentials

Câu lệnh bước 4 mặc định **dry-run**. Chỉ thêm `--execute` nếu thực sự muốn huấn luyện, đã có CUDA, không có conflict tài nguyên, đã cài package phù hợp, W&B/HF secrets theo yêu cầu tracker. `--execute` có thể phát sinh chi phí Vast. **Không chạy cả 4 nhánh cùng lúc trên cùng 2 T4** vì training peak VRAM/throughput xung đột. Chạy từng nhánh, ghi seed 44, config, GPU peak, wall time, Val100 score và toàn bộ loss. Chỉ chạy Test1000 trên actor best đã chọn từ Val100.

## Bước 6: so sánh thí nghiệm công bằng

Shared và Independent có số actor/optimizer khác nhau theo đúng biến thí nghiệm. Mỗi cặp cần cùng kịch bản, seed44, E/B/U/R, FP32, Val seeds và scoring function; log cả **joint transitions**, vector steps, optimizer updates, normalized exposure, training time và eval time. Thứ tự train có thể ảnh hưởng đến GPU quota; kiểm soát điều kiện phần cứng.

Những điều chưa chứng minh: hoàn thành 11k/20k trong phiên 12h, speedup 100×, tăng điểm 100×, cực đại GPU RAM, training-resume hoàn chỉnh nếu Kaggle 12h ngắt ngang. Có thể chạy 1 seed cho engineering pilot; kết luận paper cần lặp lại nhiều seed và interval kết quả.
