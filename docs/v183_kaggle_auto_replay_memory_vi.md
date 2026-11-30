# V183 — Kaggle T4×2: giữ replay FP32 500k với 30 GiB RAM giới hạn phiên

## Dữ liệu phiên Kaggle và nguyên nhân lỗi V182

- Người dùng cung cấp: GPU Tesla T4 × 2 (mỗi GPU 14.56 GiB total), Warp 1.18.0, cross-device smoke PASS.
- Kaggle Session panel: **RAM 592.5 MiB / Max 30 GiB**; disk **2.1 GiB / Max 57.6 GiB**; session cap 12 hours.
- Notebook V182 báo `MemoryError: V140 replay needs 12.41 GiB plus 4.0 GiB reserve, available 9.01 GiB on cpu`.
- V140 cũ chọn `min(/proc/meminfo MemAvailable, cgroup limit-current)`; trên node dùng chung, `/proc/meminfo` có thể là RAM khả dụng của *host*, không phải quota process. Không được khẳng định chắc chắn nguồn 9.01 GiB từ ảnh/paste; phải kiểm tra cgroup thật trong container.

## Cách V183 tự chọn storage

1. Đọc `host_memory_diagnostics()` từ `/proc/meminfo` và hạn mức cgroup v2 (`memory.max/current`) hoặc v1 (`memory.limit_in_bytes/usage_in_bytes`). Nếu có cgroup hữu hạn phù hợp phần cứng, ưu tiên **remaining cgroup quota**. Vẫn yêu cầu **500k FP32 × 6 UAV × 553 obs = 12.41 GiB** + ít nhất **4 GiB** dự phòng.
2. Khi quota cgroup đủ, **CPU RAM replay giữ nguyên V141**, không đổi algorithms/MAC/DS/reward; nếu 30 GiB và current khoảng 0.58 GiB thì cgroup headroom lý thuyết ≈29.42 GiB >16.41 GiB, nhưng đo lại vào lúc thực chạy.
3. Nếu RAM check không đủ (hoặc chỉ có host-global meminfo =9.01 GiB), thử exact **`disk_mmap`** cho 500k transitions, chỉ chọn khi có ≥12.41 GiB disk +6 GiB reserve và ≥4 GiB RAM transient; ưu tiên `/kaggle/temp` (không ở Kaggle Output), nếu không có thì `/kaggle/working` và xóa scratch sau trainer. Dữ liệu float32 và int64 không lượng tử hóa, kiểm tra parity dữ liệu/mẫu với RAM replay.
4. Nếu cả hai không đạt, **dừng trước training**. Không bỏ kiểm tra OOM và không tự động giảm 500k/4096/8192.

## Khác biệt quan trọng về hiệu suất

- Mmap là **fallback** có thể gây random disk I/O đáng kể (minibatch 8192, 4 learner updates per vector step). Không có bằng chứng Kaggle T4×2 toàn bộ Training20k hoàn thành trong hạn 12 giờ. Mmap có thể làm chậm nhiều; **RAM luôn được ưu tiên**.
- File replay mmap là scratch, **không phải checkpoint để resume**. Không thay đổi semantics actor/reward, nhưng benchmark throughput/training convergence trên hai backend chưa thực hiện trên Kaggle.
- Trạng thái `replay_backend` được ghi vào `execution_plan.json`, `result.json` và config W&B (`replay_storage_backend`); W&B group tách `-DISKMMAP` khi disk fallback. Hugging Face vẫn nhận JSONL ZIP và actor model theo cơ chế cũ.
- Nguồn upstream scenario V157, 6 UAV, 15 targets, 2 actions XY, E4096/B8192, Train20k/Val100/Test1000, seed44, replay_capacity500k được giữ nguyên. Không sửa sáu pinned/frozen source và learner YAML.

## Chạy trên Kaggle

1. Notebook local Downloads: `/home/aduy/Downloads/UAV_V183_E4096_B8192_R500K_T4X2_AUTO_MEMORY.ipynb`.
2. Import notebook mới, chọn **GPU T4 × 2**, bật **Internet**, cấp quyền Kaggle Secrets `WANDB_API_KEY`, `HF_TOKEN`. Notebook trong Downloads đã đặt `RUN_FULL_FLOW=True`, `REPLAY_MODE="auto"`.
3. Run All; xem output cell CUDA/preflight: `Memory source` và `Replay storage: cpu_ram` (ưu tiên) hoặc `disk_mmap` (fallback).
4. Đọc logs `/kaggle/working/uav_v183_install.log`, `/kaggle/working/uav_v183_runs/kaggle_v183_launcher.log`, và per-run `training.stdout.log`, `tracking.stdout.log`, `post_training.stdout.log`. Hoàn tất chỉ khi `supervisor_result.json` xác nhận `fullflow_complete=true`.

## Phạm vi kiểm chứng

Đã test CPU: cgroup v1/v2/global fallback, preflight có dự phòng, disk preallocation, replay ring FIFO/sample parity ở kích thước nhỏ, chọn backend notebook, launcher forwarding, scratch cleanup, manifest/policy và regression. **Chưa chạy full Kaggle T4×2 và chưa xác minh trong container cgroup thật**, do không thể xác thực Kaggle API từ phiên này; không tuyên bố training đã chạy.
