# Bộ nhớ, throughput và định luật Amdahl — phân biệt đo thật với ngoại suy

## Đầu vào từ chính code V201/V202
Replay lưu mỗi transition: 6×553 observation dạng FP16 hoặc FP32, 6×2 continuous FP32, 6 destination int64, scalar reward/done FP32, next pointer metadata, sparse terminal observations, pending-next observations. **Không lưu 2 bản đầy đủ current/next_obs mỗi transition:** normal successor lấy từ slot tiếp theo, nên GPU compact ít bộ nhớ hơn V157 CPU replay.

Hàm `compact_bytes(R,E,obs_dim=553,agents=6,final_capacity=65536,obs_storage_dtype='fp32')` tính phân bổ buffer **không bao gồm learner/optimizer/workspaces, PyTorch allocator hoặc Warp**. Các con số đo trên 3060 là self-reported allocation và `torch.cuda.memory_allocated()`, không phải peak Kaggle T4.

| Chế độ | R | E | Replay GiB | Reserve GPU learner | Chọn |
|---|---:|---:|---:|---:|---|
| Kaggle T4x2, FP32 | 524,288 | 512 | 7.354 | 4 GiB trên GPU1 | Nên thử chuẩn FP32 trước |
| Kaggle T4x2, FP16 storage | 1,024,000 | 1024 | 6.852 | 4 GiB trên GPU1 | Lựa chọn nhanh cần kiểm định sai số/nhiệm vụ; không gọi exact FP32 |
| Kaggle T4x2, FP32 1M | 1,024,000 | 1024 | 13.592 | 4 GiB trên GPU1 | **Không hợp lệ theo ngưỡng safe**: 17.592 GiB>16 GiB/card |
| Vast RTX3060 12GiB FP32 | 262,144 | 256 | 4.082 | 5.5 GiB (cùng GPU0) | Có pilot GPU thực tế 4 nhánh; 11k/20k chưa chạy |
| Vast RTX3090/4090 24GiB FP32 | 1,024,000 | 1024 | 13.592 | 5.5 GiB GPU0 | Dự tính vừa; 24GB model chưa đo trực tiếp |

### Kết quả RTX3060 GPU replay microbench (mẫu synthetic)
Trong `reports/v202_evidence/rtx3060_replay_*.json`, sample B2048 có synchronize trước/sau mỗi lần (18 samples + 8 warmups), CUDA 3060 12GiB, **không chạy Warp learner concurrent**:
- R262144 E256: FP16 1.119ms, FP32 0.973ms;
- R524288 E512: FP16 1.113ms, FP32 0.968ms;
- R1024000 E1024: FP16 1.133ms, FP32 test không đủ 12GB;
- Bộ nhớ ring FP32 R524288 đúng ~7.354 GiB (`torch.cuda.memory_allocated()` ~7.374GiB sau fill), FP16 R1024k ~6.852GiB.

Khẳng định `sample()` luôn độc lập R là **mô hình O(B×D)**, không phải tính chất bất biến đo thời gian: random gather/fragmentation/cache/allocator và GPU memory pressure còn ảnh hưởng.

### Cách tính các budget công bằng
Với E environments vector, B batch mỗi update, U optimizer updates mỗi vector step, `S=U×B/E` mẫu được lấy trên mỗi transition được thu thập, `U/E` optimizer updates per transition. Giữ **E1024/U4/B2048 = E512/U2/B2048 = E256/U1/B2048** cùng S=8, U/E=0.00390625, không ngụ ý hội tụ hoặc runtime bằng nhau: nhiều vector steps hơn khi E thấp, GPU scheduling khác.

`C_H=R/(E×1000)`: với E1024/R1024k=1, E512/R524288=1.024, E256/R262144=1.024; đó chỉ là **capacity tương đương một horizon**, không là yêu cầu lý thuyết của vanilla SAC/TD3. R500k→1M làm độ tuổi replay/khác policy thay đổi, có thể tốt/xấu tùy trải nghiệm.

### Tính lại evaluation stride (đây là lỗi quan trọng của ZIP nhận định cũ)
Giả sử mọi episode dùng đúng H1000 bước: `estimated_vector_steps = ceil(episodes×H/E)` và actor snapshot candidates `1+ceil(steps/stride)`, bao gồm initial và terminal.
- V157 E4096,20k, stride100: ~50+2 snapshots (~51 trong logger thực).
- E1024,20k, stride500: ~41 candidates, **không phải 11**. Muốn ~11 thì stride2000.
- E512,20k, stride4000: ~11 candidates; E256 stride8000: ~11 candidates.
- E1024,11k, stride1000: ~12 candidates. Kịch bản reset sớm/tỷ lệ hoàn thành thực sẽ làm thay đổi chính xác số vector steps.
- Val100 mỗi candidate + Test1000 best-only. Giãn stride có thể **bỏ lỡ policy tốt nhất**, cần khóa cùng schedule cho Shared/Independent trước khi thí nghiệm.

### Amdahl: Không thể suy ra speedup training thật chỉ từ kernel microbench
Trong log HF `v1767ad3ed22d163`, ~3h04m22s gồm ~2h21m32s train/setup và ~42m51s posttrain Val/Test/finalize. Đây là **stage duration từ resource logger**, không CUDA profiler. Phân bố `51.11% replay CPU`, `43.20% learner` là scope proxy **RTX3060**, không thể coi là breakdown Kaggle T4 đã đo.

Amdahl: `S=1/[f_replay/s_replay + f_learner/s_learner + f_rest]`. Nếu áp proxy f_replay=0.5111, learner=0.432, rest=0.0569 và *giả sử* s_replay=30, s_learner=1.12, thì training speedup kịch bản **~2.18×**; không bảo đảm khi chuyển E/B/U/hardware. Nếu giữ E1024 và stride500, Val candidates vẫn ~41, không thể mượn hệ số eval của E4096 stride500 (~11). **Không có đo E2E V202 Kaggle hoặc validation score V202 để chứng minh 2.32×–2.48×**.

**NVIDIA T4**: 16 GiB từng card, kiến trúc Turing (không BF16 tensor-core native), full FP32 có độ chính xác mantissa cao hơn FP16 và BF16. Kết quả reward/accuracy của FP32 có tốt hơn hay không bắt buộc phải thực nghiệm; giữ toàn FP32 cho baseline là lựa chọn đánh đổi hiệu năng để bảo toàn giá trị.
