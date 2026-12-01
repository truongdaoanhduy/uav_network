# Phán quyết từng nhận định trong ZIP V201_VS_V157_REPLAY_500K_VS_1M

Nguồn user: `UAV_V201_VS_V157_REPLAY_500K_VS_1M_FINAL_EVIDENCE.zip` có 5 tài liệu markdown/csv. Đối chiếu V201 source commit `08455e6a64e31593951efba1826fc776c6c3b8ec` và số đo RTX3060 V202.

| Nhận định trong ZIP | Kết quả kiểm tra | Vì sao / loại bằng chứng |
|---|---|---|
| E4096,R500k,H1000 => C_H≈0.122 | **ĐÚNG (số học)** | 500000/(4096×1000)=0.12207; R là joint transition, không phải 6 hàng/UAV |
| C_H=1.0 là ngưỡng bắt buộc chuẩn Q1/A*, C_H<1 mất khả năng học | **KHÔNG CÓ CHỨNG CỨ bắt buộc** | Replay sampling transition-level; Fedus ICML2020 cho thấy lợi ích tăng capacity phụ thuộc thuật toán. C_H chỉ biểu diễn khoảng bước/env lưu tương đương, không là quy tắc hội tụ TD3/SAC |
| Trên Kaggle2×T4, E1024,R1M replay FP16 ≈6.85 GiB | **ĐÚNG về phân bổ byte** | `compact_bytes` và GPU RTX3060 đã xác nhận replay 6.852GiB; riêng T4 chưa có test full peak |
| 1M Replay FP32 lên cuda1 vẫn đủ | **SAI theo preflight bảo thủ** | Với FP32 ≈13.5915 GiB + 4 GiB reserve > 16GiB T4, fail closed; không pool VRAM 2 GPU |
| Giảm replay 1M→500k chắc chắn không nhanh hơn | **CHƯA THỂ KHẲNG ĐỊNH TỔNG QUÁT** | sample(B2048) RTX3060 FP16 R524k=1.11 ms vs R1024k=1.13 ms, chênh nhỏ trong phép đo này; FP32 R524k=0.97ms; allocator/cache/memory pressure ảnh hưởng theo workload |
| FP32 compute 'highest' = FP32 replay nguyên vẹn V201 | **SAI** | V201 hardcode observation vào `torch.float16`, gồm `next_observation`; V202 thêm `cuda_compact_fp32` không lượng tử hóa |
| V157 full run ~3h04m trên Kaggle 2×T4 | **ĐÚNG theo resource logger** | run `v1767ad3ed22d163`: ~11,062s, ~8492s trước cuối training và ~2571s sau đó |
| 51.11% thời gian Kaggle do CPU replay, chính xác bằng profiling | **KHÔNG ĐÚNG cấp độ bằng chứng** | 51.11% là scoped stage profile đo trên **RTX3060**, không phải CUDA profiler Kaggle2×T4; không suy ra chính xác bottleneck trên T4 |
| V157 4.34TB H2D +545.6GB D2H | **ƯỚC TÍNH / CẦN PHÂN BIỆT** | thống kê/ước lượng volume luân chuyển trên CPU replay từ profiling, không phải đo PCIe byte-counter T4; throughput thực và cache overhead cần đo |
| V201 mới 2.32–2.48× E2E 20k | **CHƯA ĐƯỢC ĐO** | Microbenchmark BMM/replay RTX3060 + Amdahl, thay E4096→E1024 gây khác số vector steps, optimizer updates và Val snapshots; cần chạy thật bằng Kaggle2×T4 để chứng minh |
| `snapshot_stride=500` giảm 51→11 Val checkpoint khi đổi E4096→E1024 | **SAI TRONG SO SÁNH KHÁC E** | E4096 20k ~=5000 vecsteps => 11 snapshots; E1024 20k ~=19532 vecsteps => ~41 snapshots (step0 + bước500 + final). V202 cho phép stride=2000 ở E1024 để gần 11 checkpoint, một trade-off chọn best |
| MASAC 20k luôn dưới 4h/12h Kaggle | **KHÔNG XÁC MINH** | số liệu từ 1GPU RTX3060 scaling có điều kiện; chưa benchmark Kaggle 2×T4 chính xác cả 4 nhánh |
| Pure canonical MATD3/MASAC không thêm novel method | **ĐÚNG TRONG PHẠM VI LOSS/NETWORK** | Source gốc `canonical_continuous.py` unchanged, chỉ hai XY continuous, ReLU MLP, MSE critic, TD3 delayed target, MASAC alpha/entropy, fixed rule network comm, safe shield thuộc MDP |
| Shared và Independent khác duy nhất thông số actor sharing | **KHÔNG HOÀN TOÀN** | Chúng tất yếu khác số lượng actor/Adam; Shared không có agent-ID channel nên cùng obs→cùng deterministic action; riêng BMM V200 đã kiểm tra cùng loss definition để bớt confound |
| Có thể dùng 1 seed để thử nghiệm vận hành | **ĐÚNG** | Seed44 pilot phát hiện logic/memory/runtime, nhưng chưa thể kết luận ưu thế khoa học; với báo cáo paper cần lặp lại nhiều seed + CI |
| Có thể đảm bảo 100× tốc độ và 100× hiệu quả nhờ chỉnh E/B/U | **KHÔNG** | Hardware/algorithm/optimization limit + Amdahl; hiệu quả có miền [0,1] cho success/delivery, nếu giá trị gốc >1% thì không thể tăng 100× phần trăm tuyệt đối. Không tự thay thuật toán để đạt KPI |

## Chính xác điểm nào mới sửa?
- Mở tùy chọn replay `cuda_compact_fp32`, tất cả observation và terminal next observation lưu/đọc FP32 chính xác. **Lỗi tìm thấy bằng red test**: có một `dtype=torch.float16` còn sót ở `add_batch` khi chép `_pending_next`, khiến 2 bài test exact fail trên CPU/GPU. Đã sửa và green tests.
- Mở E256/R262144/U1 và `snapshot_stride ∈ {2000,4000,8000}` để tránh tự tăng số update/Val khi chạy trên GPU ít VRAM.
- Sửa memory preflight sử dụng `args.envs` thật thay cho `1024` hardcode.
- **Không** sửa frozen scenario, loss function, optimizer reference hay phương trình vật lý.

Các bằng chứng chi tiết: `reports/v202_evidence/*.json`, `tests/test_v202_exact_fp32_replay.py`, `reports/v202_evidence/*pytest*.log` và ZIP input archive nguyên trong `INPUT_EVIDENCE`.
