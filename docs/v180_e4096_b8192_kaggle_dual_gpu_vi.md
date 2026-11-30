# V180 — E4096/B8192, Kaggle T4 x2: launcher-only experiment (2026-11-30)

## Scope

Nhánh thử nghiệm `experiment/v180-e4096-b8192-kaggle-dualt4-20261130`, tách từ V179 tại `f1df7b327b97eaef986701e6489a19c9f8fe844d`.

- Train **20.000 completed episodes**, V157 DS-only H1000, 6 UAV, 15 mục tiêu, 2 actions XY. **4.096 parallel worlds**, **batch 8.192**.
- Giữ `replay_capacity=500000` trên CPU, `learning_starts=131072`, MATD3 uniform warmup 131072, 4 learner updates/vector-step, seed 44.
- Giữ nguyên sáu pinned source/config (scenario, canonical algorithm, three algorithm variants, learner YAML). Giá trị `runtime.num_envs` và `batch_size` trong YAML tên V145 vẫn ở E1024/B2048; runner `configure_learner` ghi đè **bằng CLI trước khi khởi tạo**, không sửa frozen YAML.
- V173 standalone vẫn mặc định E1024/B2048. **V176 deferred full-flow trên nhánh V180 mặc định E4096/B8192**; chỉ nhận cặp này; historical V157 launcher vẫn từ chối ngân sách khác.
- Snapshot Actor ở 0, mỗi 100 vector steps và final, manifest tự tính `true_transitions = vector_step * envs`. Manifest cũ không có trường `envs` được đọc theo E1024; cặp metadata mismatch phải bị từ chối.
- Paired deterministic Val100 trên từng Actor, chọn Best, Test1000 trên Best, W&B/HF đầy đủ; không thay reward, DS, Warp MAC, safety, actor/critic/loss/optimizer.

## Kaggle: hai GPU T4 không gộp VRAM

Kaggle thông báo hai Tesla T4 độc lập, mỗi GPU 16 GB (tham khảo: https://www.kaggle.com/product-announcements/735239). Tối ưu **ưu tiên tính khả thi bộ nhớ**, chưa khẳng định nhanh nhất:

| Thành phần | Thiết bị split | Lý do |
|---|---|---|
| 4096 NVIDIA Warp environments, sensing, DS/MAC | `cuda:0` | Giữ toàn bộ thế giới trong một GPU để không thay kernel/phân vùng radio |
| Decentralized actors + centralized critics, batch 8192 | `cuda:1` | Dành VRAM GPU riêng cho PyTorch learner và cập nhật tham số |
| 500k FP32 compact replay | `cpu` | Không chiếm 12.4 GiB VRAM của một T4 |
| Torch ↔ Warp observation/action | explicit `.to(cuda:1)` và `.to(cuda:0)` | Dùng tính năng sẵn có, không NCCL/DDP, không đổi thuật toán |

Các tensors/gradients của một learner nằm trên GPU1; action/observations phải truyền qua lại GPU0↔GPU1. T4 x2 có thể không có đường NVLink/P2P nhanh; **PCIe transfer + synchronization có thể khiến split chậm hơn single-GPU**. `DataParallel`/`DDP` trên chính actor-critic hiện tại không phù hợp khi chưa triển khai gradient/replay/target syncing chuẩn của multi-agent off-policy RL; không tùy tiện nhân đôi hai trainer và gọi đó là một run.

Tham khảo chính thức: https://docs.pytorch.org/docs/stable/notes/cuda.html ; https://nvidia.github.io/warp/latest/user_guide/interoperability/pytorch.html

## Chạy khô/chuẩn bị Kaggle

Từ source V180:

```bash
python scripts/maintenance/export_v180_kaggle_notebook.py
```

Notebook được tạo ở `outputs/UAV_V180_E4096_B8192_DUAL_GPU_KAGGLE_UI.ipynb` (không commit). Upload lên Kaggle, chọn **GPU T4 x2** và **Internet On**; đặt `WANDB_API_KEY`, `HF_TOKEN` bằng Kaggle Secrets. Mặc định `GPU_LAYOUT="split"` và `RUN_FULL_FLOW=False` để **chỉ dry-run**. Notebook kiểm tra số GPU, transfer smoke, RAM cho replay và disk. Đổi `RUN_FULL_FLOW=True` chỉ sau khi xác thực máy và chấp nhận chi phí/quota.

Dry-run command (không khởi chạy 20k):

```bash
python scripts/gpu/v176_deferred_launch.py --algorithm matd3 --offline-ok \
  --world-device cuda:0 --learner-device cuda:1 --runs-dir outputs/v180_runs
```

Lệnh trên chỉ chạy trên máy có source V180. Để chạy thật, gỡ `--offline-ok`, cung cấp W&B/HF credentials, thêm `--execute`. Trên Vast **1 GPU**, dùng cả hai cờ `--world-device cuda:0 --learner-device cuda:0` — còn nếu máy không có đủ VRAM cho E4096/B8192 thì preflight/smoke phải dừng; không hạ lén budget.

## Rủi ro scientific budget và throughput

- Theo H1000, ngân sách vector-step được runner suy ra là **5000 bước tối đa** (ceil(20000/4096) × 1000). Đây là số bước **dự phòng** khi episodes kéo dài đến H1000; việc kết thúc sớm có thể đạt 20k completed episodes trước 5000 vector steps. Không coi 5000 là thời lượng thực tế đã đo.
- `learning_starts=131072` ⇢ 32 vector steps E4096 (E1024 là 128).
- Giữ 4 updates/vector-step ⇢ mật độ updates/transitions của E4096 là 4/4096 thay vì 4/1024. Học **không tương đương** V179: batch tăng 4x, số bước tối ưu và tần suất snapshot đổi. Kết quả phải công bố là **experiment profile V180**, không được ngầm so sánh cùng budget SGD.
- Replay compact 500k × (2 × 6 × 553 + 6 × 2 + 2) FP32 + destination Long ≈ 12.41 GiB. Cần tối thiểu thêm 4 GiB RAM khả dụng khi preflight; còn cần bộ nhớ OS/PyTorch/Warp.
- **Chưa chạy thực nghiệm live Kaggle 2×T4, full E4096/B8192 Warp+learner smoke, throughput benchmark, Train20k–Val100–Test1000 hay W&B/HF authenticated upload.** Cần so sánh peak VRAM, host peak RSS, bước/giây, GPU utilization, latency copy, và metrics convergence trên cả single/split (chỉ khi single cấu hình fit).
- `RUN_FULL_FLOW=True` có rủi ro giới hạn phiên Kaggle; Actor-only snapshot **không** phải full-state resume. Không xác nhận `fullflow_complete` nếu thiếu `supervisor_result.json`/tracking exit0.
