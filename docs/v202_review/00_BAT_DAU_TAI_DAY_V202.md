# V202 — FP32 replay, vanilla MATD3/MASAC, four-way parameter-sharing audit

**Đây là một nhánh thử nghiệm mới từ V201**: bổ sung **lựa chọn lưu replay FP32 nguyên độ chính xác**, chứ **KHÔNG** sửa loss/actor/critic/physics/belief/reward V157. Chỉ thí nghiệm 1 seed (seed44) hiện tại; chưa có kết quả Train11k/20k V202 hoặc Test1000. **Không tuyên bố 100× tốc độ hay 100× reward/accuracy.**

## Cấu trúc
- Full source: file ZIP có nguyên toàn bộ file Git của nhánh V202, trong đó `uav_network/algorithms/baselines/canonical_continuous.py` và `research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml` **byte-for-byte không đổi từ V201**.
- Code mới: `scripts/gpu/v196_cuda_compact_replay.py` được mở rộng `obs_storage_dtype='fp32'` (giữ `fp16` cũ), nối đường đi `--replay-backend cuda_compact_fp32` xuyên suốt launcher/worker, preflight VRAM và tracking.
- `scripts/gpu/v202_replay_precision_benchmark.py`: benchmark trực tiếp sample(B2048), bản chính có kết quả RTX3060 trong `reports/v202_evidence`.
- `scripts/gpu/v202_budget_matrix.py`: tính ngân sách E,B,U,R/Val, 1 GPU/2 GPU/FP32/FP16, không giả vờ tính wall-clock.
- `scripts/gpu/v202_four_way_fp32_smoke.py`: smoke 4 nhánh V157 Warp, code tự động stop trước khi đủ episode (đầu ra exit=1 do goal unmet là **mong đợi trong smoke**).
- `tests/test_v202_exact_fp32_replay.py`: signed-zero, sparse reset, tiny DS, bitwise/FP32, FP16 reference, serialized replay, wrap, CLI, VRAM OOM fail-closed.

## Công thức và phần không được nhầm
- `R` là số **joint transitions sáu UAV**, không phải số mẫu của từng UAV (một hàng obs có `[6,553]`). `C_H=R/(E*1000)` là lượng bước môi trường tương đương trong ring, không phải bảo đảm bắt buộc để TD3/SAC hội tụ. `R<E*H` KHÔNG tự động có nghĩa học sai; cần Val100 thực nghiệm.
- Replay `cuda_compact_fp16`: mạng vẫn **tính FP32**, nhưng observation gốc bị chuyển `FP16` trong ring. `cuda_compact_fp32`: observation/next_obs chính xác FP32, continuous action/reward FP32; target/replay store không có chuyển FP16/BF16.
- `torch.set_float32_matmul_precision('highest')` và không bật `--v196-amp-fp16/--v197-amp-bf16`; FP32 NUMERIC không bảo đảm Val tốt hơn, chỉ không mất precision của observation do quantization.
- `R=1,024,000` replay FP32 V202 ở E1024 ≈13,5915 GiB, **không an toàn trên T4 16 GB nếu còn cần 4 GiB** cho learner/cuda. 2 GPU T4 KHÔNG tự động cộng VRAM thành một 32GB pool.

## Cách xem cấu hình KHÔNG chạy GPU (dry-plan)
Chạy từ gốc source V202, có Python với torch/yaml đã cài:

```bash
python scripts/gpu/v202_budget_matrix.py --episodes 11000
python scripts/gpu/v202_budget_matrix.py --episodes 20000
python scripts/gpu/v176_deferred_launch.py --algorithm matd3 \
  --gpu-mode dual --v196-fast-t4-profile --v196-batched-critics \
  --v199-independent-bmm --v200-flex-baseline \
  --v200-replay-capacity 524288 --v200-updates-per-step 2 \
  --v200-snapshot-stride 2000 --episodes 11000 \
  --envs 512 --batch-size 2048 --replay-backend cuda_compact_fp32 \
  --fp32-matmul-precision highest
```

Câu lệnh trên **KHÔNG** bật `--execute`. Để thực sự train, cần `--execute`, Kaggle 2×T4 hiển thị đầy đủ và secrets W&B/HF nếu strict tracking. Các lệnh cho cả 4 nhánh, RTX3060 và Vast24GB nằm ở `04_LENH_CHAY_1GPU_2GPU_4_NHANH.md`.

## Kiểm tra đúng điều gì?
- Bộ test replay V202 xác nhận FP32 exact trên CPU+RTX3060, và 4 đường Warp→Learner có **60 optimizer updates**, **18 vector steps**, **4.608 joint transitions** mỗi nhánh, không có exception số học. Chúng **kết thúc sớm và có status FAIL do goal episodes chưa đạt**: không được đổi thành nhãn Train PASS.
- Bộ full pytest/cold-extract/manifest sẽ được lưu trong ZIP. Khi kiểm toán, coi code này là **V202 engineering patch**, không phải một baseline mới được công bố.
