# Lệnh chạy V199, VRAM, so sánh khoa học

## Bước 1. Phân biệt 3 chế độ số học

- **FP32 tham chiếu**: `--fp32-matmul-precision highest`, không `--v197-amp-bf16`, không `--v196-amp-fp16`. Replay trên GPU vẫn lưu observation FP16 (`cuda_compact_fp16`) để fit VRAM; muốn **FP32 cả replay** cần chuyển backend CPU/`disk_mmap` hoặc phát triển GPU replay FP32 và kiểm tra VRAM với R1M.
- **TF32 opt-in**: `--fp32-matmul-precision high` + không AMP. GEMM nhận/trả FP32 nhưng tính toán nội bộ có thể TF32, **không bit-identical** với `highest`.
- **BF16 opt-in (RTX3060+):** thêm `--v197-amp-bf16`, giữ actor, Bellman/entropy/loss và optimizer FP32; BF16 chỉ ở critic GEMM. Trên T4 2GPU không bật BF16.

## Bước 2. Lệnh thực tế 1 GPU trên Vast RTX3060 12GB

Từ thư mục source với `.venv` đã có PyTorch/Warp; có thể dùng `--algorithm matd3` hoặc `--algorithm masac`:

```bash
.venv/bin/python scripts/gpu/v176_deferred_launch.py \
  --algorithm matd3 \
  --gpu-mode single --v196-fast-t4-profile --v197-vast-1gpu \
  --v196-batched-critics --v199-independent-bmm \
  --replay-backend cuda_compact_fp16 \
  --episodes 11000 --fp32-matmul-precision highest \
  --execute
```

**Điều kiện thực thi:** launcher mặc định yêu cầu W&B online và Hugging Face upload credential. Ở Vast thực nghiệm không có `WANDB_API_KEY`, preflight **đã bị BLOCK**, chưa có kết quả full training. Cấp quyền token theo hệ thống bí mật môi trường của bạn chứ **không ghi token vào source hoặc ZIP**; tính giá thuê và ngưỡng training thực tế trước khi `--execute`. Launcher sẽ chạy Train11000 (đếm completed episode) → deferred Val100/checkpoint bank → Test1000 best only, với đúng `--lr-schedule constant`, `--replay-action-mode raw`, independent actors.

**Đối chứng:** với cùng seed/hyperparameters/scenario, bỏ `--v199-independent-bmm` và `--v196-batched-critics` để dùng canonical gốc (vẫn có thể chạy GPU replay mode), rồi so sánh wall-time, sample efficiency, discovery/delivery/coverage/return. Nếu dùng BMM BF16 thêm `--v197-amp-bf16`; muốn giữ nguyên FP32 API với TF32 thì dùng `--fp32-matmul-precision high`.

## Bước 3. 2 GPU Kaggle T4×2 (chưa được chạy thật)

```bash
.venv/bin/python scripts/gpu/v176_deferred_launch.py \
  --algorithm masac \
  --gpu-mode dual --v196-fast-t4-profile \
  --v196-batched-critics --v199-independent-bmm \
  --replay-backend cuda_compact_fp16 \
  --episodes 11000 --fp32-matmul-precision highest \
  --execute
```

`cuda:0` = Warp environment; `cuda:1` = learner + 1,024,000 transitions replay (FP16 observation). T4 không có native BF16 Tensor Cores; giữ FP32 highest hoặc đo TF32 (T4 Turing không tăng tốc TF32), đừng gắn cờ BF16. Lệnh này là **cấu hình và định tuyến đã được test trên giả lập GPU count**, chưa phải Kaggle runtime PASS.

## Bước 4. VRAM định cỡ có kiểm chứng

| Thiết lập | Replay (từ `compact_bytes`) | Điều kiện và kết luận |
|---|---:|---|
| Vast 1×RTX3060 **12GiB**, E1024,R524288 | **3.71GiB** (3,982,209,024 bytes) | Real E1024, B2048, 132 world steps/20 updates trên cuda0 PASS về numerical, process FAIL mục tiêu episode do dừng sớm. Reserve preflight ~5.5GiB; tổng budget ~9.2GiB; chọn **≥12GiB** dưới cấu hình này |
| Vast 1× GPU, E1024,R1,024,000 | ~**6.85GiB** + reserve 5.5GiB | tổng tối thiểu >12GiB theo preflight; **≥16GiB** lý thuyết sát, **24GiB** an toàn hơn (cần đo peak, card khác có thể lệch) |
| Vast 1× GPU, R1,024,000 full-FP32 obs | ~13.7GiB replay riêng, hơn do allocator/metadata | **24GiB+** là điểm bắt đầu thử; chưa có GPU replay FP32 hoàn chỉnh được kiểm thử trong V199 |
| Kaggle 2×T4 16GiB riêng mỗi GPU | ~6.85GiB trên cuda1 + ~4GiB learner reserve | Routing đã unit test; **2×16GiB dự kiến fit**, nhưng CUDA T4 dual chưa đo peak/throughput |

R524288/E1024 = **512 vector steps buffer**, **không phủ toàn bộ horizon 1000**, nên replay retention và kết quả học có thể thay đổi. Đây là thỏa hiệp bộ nhớ (không phải Vanilla full-precision replay).

## Bước 5. Các bước để kiểm chứng tăng tốc và accuracy bằng khoa học

1. Khóa **chung môi trường** V157, 6UAV, 15 targets, H1000, 2XY, seed, replay definition, UTD, budgets (transitions, updates, wall-clock). Mọi thay đổi optimizer/actor architecture/LR đều cần nhãn rõ.
2. Trên cùng GPU/seed, đo `original_fp32` vs `independent_bmm_fp32` trong learner microbench để kiểm tra execution acceleration mà không thay policy; so sánh strict `highest` với TF32/BF16 trong ablation riêng.
3. Chạy đủ Train11000 / Val100 / Test1000 cho từng MATD3/MASAC với ít nhất **3–5 seed** (khi ngân sách cho phép), chọn checkpoint chỉ bằng Val100, Test1000 duy nhất sau đó; log `Discovery/Delivery/Coverage/AUC/Return`, shield-cost, action saturation, nonfinite, elapsed time, GPU memory, energy. Dùng paired evaluation seeds.
4. Report *return absolute delta, normalized IQM, success rate, confidence intervals* thay vì tỷ lệ `return×100` có thể vô nghĩa khi baseline âm/gần0.
5. Các phương pháp cải thiện LayerNorm/SimBa/HL-Gauss/C51/reward penalty phải là **Proposed**, không bật vào baseline. Khi chưa chạy không ghi tăng Return 2–5×.

**Ngân sách năng lực:** E1024/B2048/R524288 tối thiểu **12GB card cho đơn GPU** đã pilot; với replay lớn 24GB phù hợp hơn. Bị chặn bởi dung lượng trên từng GPU, không cộng VRAM hai card thành một khối.
