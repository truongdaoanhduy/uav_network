# Bằng chứng red/green, kiểm thử và SELF-REVIEW (một AI, không có subagent độc lập)

## Quy trình thực thi
1. Clone bằng worktree từ V201 `08455e6a64e31593951efba1826fc776c6c3b8ec` sang V202 riêng; **giữ nguyên** 2 SHA của V157 scenario và `canonical_continuous.py`.
2. Thêm backend FP32 qua allocator, lệnh CLI và preflight CUDA; giữ FP16 cũ là opt-in ablation riêng.
3. **Red tests**: đầu tiên `test_fp32_exact_successor_terminal_and_negative_zero` fail **trên CPU và RTX3060** vì `_pending_next.copy_` vẫn dùng `dtype=torch.float16`, dù current observation đã FP32.
4. **Green fix**: cập nhật dtype `_pending_next` sang `self.obs_torch_dtype`, tests exact FP32, signed zero, tiny DS và full replay snapshot pass. Không giả vờ unit test đủ để kiểm định Return.
5. Real GPU RTX3060 sample benchmark B2048 (18 phép đo + 8 warmups) cho R262144/524288 FP16+FP32 và R1024000 FP16.
6. Bounded Warp V157→GPU FP32 replay→Optimizer for 4 nhánh, **18 vector steps, E256, B1024 smoke-only, warmup override1024**: mỗi nhánh 4608 transitions, 60 optimizer updates. Script cố ý cắt trước 11k; runner trả status FAIL *do incomplete goal*, phải ghi rõ.
7. Full pytest run đầu: **1419 PASS,9 SKIP,2 FAIL** thuộc root/research SHA manifest chưa refresh khi sửa code. Manifest phải refresh từ staged source và verify lại, không miễn/skip hai tests.
8. Chạy full pytest lần cuối, `verify_source_manifests.py --check`, `check_project_policy.py --scope full` và kiểm tra ZIP git-free, log bằng chứng nằm `EVIDENCE` release. Chỉ đánh PASS nếu log thực tế xác nhận.

## SELF-REVIEW: phản biện 7 rủi ro
- [x] Missing FP16 hardcode trong pending next: **bị test phát hiện, đã sửa**, rerun exact CPU/CUDA.
- [x] Signed-zero `+0.0` vs `-0.0` cho successor alias: V202 FP32 so sánh theo raw int32 bits, không dùng `==` gây sai alias. V202 FP16 so sánh giữ nguyên như cũ.
- [x] Nhầm 2 GPU T4 có thể cộng VRAM: budget kiểm tra **device per card** với reserve 4GiB, reject FP32 1M T4 trong unit test.
- [x] Ở E512 hoặc E256, memory preflight trước đây vẫn dùng E1024: đã sửa dùng `args.envs` thật, giảm lỗi ước lượng pending obs.
- [x] Shared khác independent ở agent loss mask: V200 shared code bỏ mask để giữ definition V192, BMM independent có parity test, V202 không động vào loss hoặc actor networks.
- [x] Training 20k E1024, stride500 không giảm ~51→11 val snapshots: chứng minh `ceil(20000×1000/1024/500)≈40` + step0, đã bổ sung stride=2000/4000/8000.
- [x] Precision FP32 không nhất thiết cải thiện Return so với FP16: tests chỉ xác nhận replay không lượng tử hóa; cấm quảng cáo 100× accuracy hay E2E speed.

## Chưa kiểm định được
- Kaggle 2×T4 12h E2E 11k/20k, wall time và peak CUDA tổng; không có Kaggle connected runner. GPU hiện truy cập được là **Vast RTX3060 12GiB**.
- Full-state Kaggle multi-session resume hoàn chỉnh actor bank+replay+Warp+tracker; actor-only snapshots không thể đảm bảo train resume.
- So sánh Val100/Test1000 mới giữa 4 nhánh, Return/Discovery/Delivery/Coverage/AUC; cần train thật. Rng/cuda deterministic exact reproducibility trên hai GPU/hardware không thể khẳng định.

## Nguyên tắc phát hành
Không có model/optimizer algorithm changes. Self-review ở đây do **cùng một AI** thực hiện; không quảng cáo review thứ hai, không tuyên bố formal proof hoặc CPU↔GPU physics parity ngoài các test thật.
