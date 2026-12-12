# ĐẶC TẢ PHÂN XỬ TRACK 3 (ADJUDICATED SPECIFICATION): KAGGLE 2×T4 FP32 VRAM BUDGET, 1M REPLAY, ZERO-SYNC WARP-CUDA TRAIN & EVAL

**Vai trò**: Agent 3C — Adjudicator & Systems Verifier (Thực thi nghiêm ngặt quy tắc xác minh 2+1 giữa báo cáo độc lập 3A và 3B trên mã nguồn thực tế `work_v394_v2`).  
**Mã nguồn đối chiếu**: `/working_dir/c_1576c711e877ab7e/work_v394_v2`  
**Cấu hình phần cứng mục tiêu**: Kaggle 2× NVIDIA Tesla T4 (`sm_75` Turing, 16 GB GDDR6 danh định / **15.00 GiB = 15,360 MiB** khả dụng sau ECC trên `nvidia-smi`, ~14.74–14.90 GiB cấp phát thực tế trong PyTorch; 40 SMs, 2,560 nhân CUDA FP32, **8.1 TFLOPS FP32 đỉnh**, **320 GB/s** băng thông bộ nhớ, PCIe Gen3 ×16 ~12 GB/s, **KHÔNG có NVLink**, **KHÔNG có TF32**).  
**Ràng buộc cứng**: Lưu trữ và tính toán **nghiêm ngặt IEEE-754 FP32** (`torch.set_float32_matmul_precision('highest')`, cấm FP16/BF16/AMP), **`num_agents = 6`**, **`num_envs = 1024`**, **`replay = 1,000,000`** (căn chỉnh vòng **`1,000,448 = 1024 × 977`**), **`batch_size = 2048`**, 100% nằm gọn trong **1× Tesla T4**.

---

## 1. Tóm tắt Phân xử (Adjudication Matrix: 3A vs 3B → Kết luận 3C)

| Hạng mục đối soát | Đề xuất Agent 3A | Đề xuất Agent 3B | **Phán quyết 3C (Đã kiểm chứng bằng Python trên `work_v394_v2`)** |
|---|---|---|---|
| **1. Warp `NetworkV67` VRAM (`E=1024`)** | `0.841 GiB` (`q_cap=32`) → Tổng Warp `0.865 GiB` | `1.439 GiB` (`q_cap=200`) → Tổng Warp `1.466 GiB` | **CHỌN 3B**. Kiểm tra trực tiếp `train_fullflow_v336.py` & `v311_uavnetsim_single_source.py` xác nhận `SOURCE['queue_cap'] = 200` và `canonical_network_overrides()['queue_capacity'] = 200`. 3A tính nhầm theo mặc định `q_cap=32` của `make_shapes_v67`, thiếu **`0.598 GiB`** (`612.12 MiB`). |
| **2. Khả năng chứa 1M FP32 Replay trên 1× T4** | Đạt (`~4.38 GiB` tổng) | Đạt (`~5.56 GiB` tổng) | **ĐỒNG THUẬN 100% — VỪA DƯ DẢ TRÊN 1× T4**. Tổng VRAM thực tế (`q_cap=200` + caching reserve `0.50 GiB`) là **`5.557 GiB` (37.0% của 15.0 GiB)**, dư **`9.34–9.44 GiB`**. Không cần sharding 2 GPU hay offload pinned RAM. |
| **3. Bố cục Ring Replay (`(E,T)` vs `(T,E)`) & Cột `done`** | `(E=1024, T=977, 6, D)` + lưu thêm `done` (`uint8`, 1 B/tr) → `2.186 GiB` | `(T=977, E=1024, 6, D)`, không lưu `done` dư (suy ra từ `kind`) → `2.185 GiB` | **CHỌN 3B (`(T, E, ...)`)**. Ghi `obs[t_ptr] = obs_batch` theo trục `T` là **1 lần copy liên tục 2.11 MiB (zero-strided)** thay vì ghi nhảy bước (strided ~2.1 MB) của `(E, T)`, trong khi random gather `(B, 6, D)` có tính coalesced y hệt. Giữ kiểm tra `view(int32)` của 3A chỉ trong chế độ debug/parity. |
| **4. Ước lượng T4 FP32 Learner Roofline (`B=2048`)** | `54.84 GFLOPs` → `~10.0 ms/update` (hiệu suất 68%) | `54.83 GFLOPs` → `12.5–17.0 ms/update` (hiệu suất 40–55%) | **CHỌN 3B (`12.5–17.0 ms/update`)**. Sàn vật lý FP32 trên T4 (8.1 TFLOPS) là **`6.77 ms`**. Với MLP hẹp `256×256` + `bmm` + Adam + EMA, hiệu suất thực tế 40–55% (`~14.5 ms` trung vị) tin cậy hơn nhiều so với 68%. *(Lưu ý: nếu dùng Shared-Param Team Critic thì FLOPs giảm **3.94×** xuống `13.93 GFLOPs` → `~4–5 ms/update`!)* |
| **5. Thời gian 1 bước Warp GPU (`E=1024`)** | `25–60 ms/step` | `4–8 ms/step` | **DẢI HIỆU CHỈNH `5–35 ms/step`**. Do `v380_neighbor82_schema.py:116` đang khóa `world_device != 'cpu'`, chưa có số đo thực trên T4. Phụ thuộc mật độ sự kiện CSMA/CA và phân nhánh warp; cần đo thực tế ngay sau khi vượt cổng parity CPU–CUDA. |
| **6. Vectorized GPU Eval (`E_eval`)** | `E_eval = 1024` (1-wave Test1000 + 10-ckpt Paired Val100) | `E_eval = 64..256` (sửa lỗi khởi tạo kép ở `evaluate_terminal_pdr_v394.py`) | **KẾT HỢP CẢ HAI**. (1) Vá lỗi khởi tạo kép & `2H` sync trong `evaluate_terminal_pdr_v394.py` (phát hiện của 3B); (2) Dùng `E_eval = 128–256` cho Async/Inline Val100 trong lúc train (`~200–370 MiB`); (3) Dùng `E_eval = 1024` (`1.466 GiB`) cho **10-checkpoint Paired Val100** và **1-wave Test1000** sau train. |
| **7. Kiến trúc đa GPU Kaggle 2×T4** | Mode A (2× Parallel Seeds) mặc định; Mode B (Train+Eval) phụ; Loại bỏ DDP & Split | Mode A (2× Parallel Seeds) mặc định; Mode B (Train+Eval) phụ; Loại bỏ DDP & Split | **ĐỒNG THUẬN 100%**. Mode A cho tốc độ tổng hợp **~1.98×–2.00×** (0 B/step qua PCIe). Tuyệt đối không dùng DDP (AllReduce 12.9 MB qua PCIe Gen3 mỗi 14.5 ms gây nghẽn 20–35%). |

---

## 2. Kết quả Kiểm chứng Toán học Byte-Level (Python Verification Output)

Đoạn mã kiểm chứng chạy trực tiếp trên `/working_dir/c_1576c711e877ab7e/work_v394_v2` (nhập trực tiếp `make_shapes_v67`, `canonical_network_overrides`, `SOURCE` và kiểm tra từng dòng lỗi trong `v197`, `v380`, `v383`, `v394`):

```text
1. SOURCE['queue_cap'] = 200
   canonical_network_overrides() queue_capacity = 200

=== 1. WARP NETWORKV67 EXACT BYTES (E=1024) ===
q_cap= 32: per_env=  881,930 B | E=1024 total=  903,096,320 B =  861.26 MiB = 0.8411 GiB
q_cap=200: per_env=1,508,738 B | E=1024 total=1,544,947,712 B = 1473.38 MiB = 1.4388 GiB
    Top 5 SoA (q_cap=200):
    q_word1               (7, 200, 62)  uint32  : 339.06 MiB
    q_word0               (7, 200, 62)  uint32  : 339.06 MiB
    ack_origin_gen        (6, 7, 2400)  int16   : 196.88 MiB
    dsdv_delivered_bitmap (7, 7, 512)   uint32  :  98.00 MiB
    source_attempt_key    (7, 6, 512)   int32   :  84.00 MiB (+ source_attempt_expiry: 84.00 MiB)

=== 2. REPLAY BUFFER EXACT BYTE MATH (N=6, E=1024, T=977 => R=1,000,448, F=32,768) ===
compact90 learned_both (V380/V394)   | D= 90, C=4 | Naive(1M)= 8.348 GiB | V383(1M)= 4.299 GiB | 3B(al)= 2.185 GiB (2272 B/tr) | 3B+OH= 2.358 GiB
compact90 + learned_ack (V392)       | D= 91, C=5 | Naive(1M)= 8.460 GiB | V383(1M)= 4.366 GiB | 3B(al)= 2.230 GiB (2320 B/tr) | 3B+OH= 2.404 GiB
compact90 fixed_hello (V376)         | D= 89, C=4 | Naive(1M)= 8.259 GiB | V383(1M)= 4.254 GiB | 3B(al)= 2.162 GiB (2248 B/tr) | 3B+OH= 2.335 GiB
compact90 fixed_both (V376)          | D= 88, C=4 | Naive(1M)= 8.170 GiB | V383(1M)= 4.210 GiB | 3B(al)= 2.139 GiB (2224 B/tr) | 3B+OH= 2.312 GiB
full95 learned_both (V365)           | D= 95, C=4 | Naive(1M)= 8.795 GiB | V383(1M)= 4.523 GiB | 3B(al)= 2.301 GiB (2392 B/tr) | 3B+OH= 2.474 GiB
full95 + learned_ack (V392)          | D= 96, C=5 | Naive(1M)= 8.907 GiB | V383(1M)= 4.590 GiB | 3B(al)= 2.346 GiB (2440 B/tr) | 3B+OH= 2.519 GiB
legacy V157/V204 (reference)         | D=553, C=2 | Naive(1M)=49.699 GiB | V383(1M)=24.952 GiB | 3B(al)=12.844 GiB (13336 B/tr)

=== 3. HYBRIDMATD3V344 PARAMS, BYTES & ROOFLINE FLOPS (B=2048, policy_delay=2) ===
compact90 learned_both (V380/V394)   | q_in=612 | A=92,172 C=222,977 Tot=3,228,756 (61.58 MiB) | Avg=54.84 GFLOPs | Floor=6.77 ms | 55%-40%=[12.3, 16.9] ms
compact90 + learned_ack (V392)       | q_in=624 | A=92,685 C=226,049 Tot=3,268,698 (62.35 MiB) | Avg=55.55 GFLOPs | Floor=6.86 ms | 55%-40%=[12.5, 17.1] ms
full95 learned_both (V365)           | q_in=642 | A=93,452 C=230,657 Tot=3,328,596 (63.49 MiB) | Avg=56.61 GFLOPs | Floor=6.99 ms | 55%-40%=[12.7, 17.5] ms
full95 + learned_ack (V392)          | q_in=654 | A=93,965 C=233,729 Tot=3,368,538 (64.25 MiB) | Avg=57.32 GFLOPs | Floor=7.08 ms | 55%-40%=[12.9, 17.7] ms

=== 4. SHARED-PARAM MATD3 / MASAC COMPARISON (B=2048, D=90, C=4) ===
Shared MATD3 (1A+2C): online=539,662 params (10.29 MiB)
Shared MASAC (1A+2C): online=540,690 params (10.31 MiB)
Shared-Team-Critic MATD3 Avg FLOPs: 13.93 GFLOPs (vs 54.84 GFLOPs independent = 3.94x fewer FLOPs!)
```

### Bảng Tổng ngân sách VRAM Chốt trên 1× Tesla T4 (`compact90`, `E=1024`, `R=1,000,448`, `B=2048`, `q_cap=200`, FP32)

| Thành phần VRAM | Lossless FP32 2D Ring (Chuẩn 3C) | Naive V383 trên CUDA (Tham chiếu) | Tỷ lệ trên 15.0 GiB T4 |
|---|---:|---:|---:|
| CUDA Driver + PyTorch + Warp JIT Context (`sm_75`) | 1.200 GiB | 1.200 GiB | 8.0% |
| Warp `OneHopWorldV365` (`E=1024`, **`q_cap=200`** + Mission/V365 buffers) | **1.466 GiB** | **1.466 GiB** | 9.8% |
| `HybridMATD3V344` Online + Target + Grad + Adam (`3.23M × 20 B`) | **0.060 GiB** | **0.060 GiB** | 0.4% |
| Replay Buffer (`1,000,448` / `1,000,000` strict FP32) | **2.185 GiB** | **4.299 GiB** | 14.6% |
| Peak Batch `B=2048` Activations + CUDA Graph Static Buffers | **0.146 GiB** | **0.146 GiB** | 1.0% |
| PyTorch CUDA Caching Allocator Fragmentation Reserve | **0.500 GiB** | **0.500 GiB** | 3.3% |
| **TỔNG VRAM SỬ DỤNG TRÊN 1× TESLA T4** | **5.557 GiB** | **7.671 GiB** | **37.0%** |
| **DỰ PHÒNG AN TOÀN CÒN TRỐNG (trên 15.00 GiB / 14.90 GiB)** | **9.443 / 9.343 GiB** | **7.329 / 7.229 GiB** | **63.0% trống** |

**Mở rộng FastTD3 `playground_mode` (Privileged Global State cho Critic CTDE)**: Nếu Critic cần thêm thông tin đặc quyền $p_t \in \mathbb{R}^P$ ngoài `obs.flatten(1)` (tái cấu trúc $s_t = [\text{flatten}(o_t), p_t]$ không nhân bản `obs`):
- `P = 64` (trạng thái toàn cục UAV/GCS/pin/hàng đợi): tốn thêm **`+0.246 GiB`** → tổng VRAM **`5.803 GiB`**.
- `P = 400` (toàn bộ bản đồ bất định GCS $20\times 20$ `gcs_min_u_v387` FP32): tốn thêm **`+1.540 GiB`** → tổng VRAM **`7.097 GiB`**.
Vẫn nằm sâu dưới ngưỡng 15.0 GiB với >7.8 GiB dự phòng!

---

## 3. Đặc tả Kỹ thuật Chốt: Lossless FP32 2D Ring Replay (`GpuRingReplayFP32`)

**Cảnh báo lỗi đã xác minh trong mã nguồn cũ**: `scripts/gpu/v197_cuda_zero_sync_replay.py` (các dòng **L24, L103, L114**) mã hóa cứng `dtype=torch.float16` ngay cả khi truyền `obs_storage_dtype='fp32'`. **TUYỆT ĐỐI KHÔNG tái sử dụng trực tiếp lớp `v197`**; phải viết mới `GpuRingReplayFP32` tuân thủ 100% `torch.float32`.

### 3.1 Cấu trúc Tensor Cố định trên `cuda:0` (`T=977, E=1024, N=6, D=90, C=4, F=32768`)

```python
observation:  (977, 1024, 6, 90)  torch.float32  # 2,160,967,680 B (2,060.86 MiB) - Lưu 1 lần, không nhân bản next_obs/state
continuous:   (977, 1024, 6, 4)   torch.float32  #    96,043,008 B (   91.59 MiB)
destination:  (977, 1024, 6)      torch.uint8    #     6,002,688 B (    5.72 MiB) - 32x nhỏ hơn one_hot FP32, bit-exact
reward:       (977, 1024)         torch.float32  #     4,001,792 B (    3.82 MiB)
terminated:   (977, 1024)         torch.uint8    #     1,000,448 B (    0.95 MiB) - Tách bạch terminated vs truncated (FlashSAC)
kind:         (977, 1024)         torch.uint8    #     1,000,448 B (    0.95 MiB) - 0=pending, 1=ring((t+1)%T), 2=sparse_final
sparse_ref:   (977, 1024)         torch.int32    #     4,001,792 B (    3.82 MiB) - -1 hoặc [0, F)
pending_next: (1024, 6, 90)       torch.float32  #     2,211,840 B (    2.11 MiB)
sparse_final: (32769, 6, 90)      torch.float32  #    70,781,184 B (   67.50 MiB) - Hàng F=32768 là sink row ghi không phân nhánh
free_slots:   (32769,)            torch.int32    #       131,076 B (    0.13 MiB) - Ngăn xếp cấp phát/thu hồi trên GPU (zero-sync)
# TỔNG CHÍNH XÁC: 2,346,141,956 B = 2,237.45 MiB = 2.1850 GiB
```

### 3.2 Quy trình `add_batch` & `sample` Hoàn toàn Zero-Sync

1. **`add_batch(obs, next_obs, cont, dest_u8, rew, term_u8, done_u8)` (Zero host sync, Zero scatter)**:
   - **Thu hồi trước khi ghi đè (`eviction-first`)**: Nếu cột `t_ptr` đã từng được ghi, trả mọi `sparse_ref[t_ptr] >= 0` về `free_slots` bằng phép `cumsum` + `torch.where(..., sink=F)` không phân nhánh.
   - **Chốt bước trước (`prev_t = (t_ptr - 1) % T`)**: Với mọi env có `prev_done[e] == 0`, `obs[t_ptr, e]` **khớp bit-exact** với `pending_next[e]` nên đặt `kind[prev_t, e] = 1` (trỏ ngầm tới `(prev_t + 1) % T`). Với các env reset (`prev_done[e] == 1`), lấy slot từ `free_slots` bằng `cumsum` không phân nhánh, ghi `pending_next` vào `sparse_final[slot]` và đặt `kind[prev_t, e] = 2`, `sparse_ref[prev_t, e] = slot`. *(Chỉ bật kiểm tra bitwise `view(torch.int32)` trong chế độ debug/test parity để không tốn băng thông ở vòng lặp chính).*
   - **Ghi liên tục O(1)**: `observation[t_ptr].copy_(obs)`, `continuous[t_ptr].copy_(cont)`, `destination[t_ptr].copy_(dest_u8)`, `reward[t_ptr].copy_(rew)`, `terminated[t_ptr].copy_(term_u8)`, `kind[t_ptr].fill_(0)`, `sparse_ref[t_ptr].fill_(-1)`, `pending_next.copy_(next_obs)`.
2. **`sample(batch_size=2048)` (<0.05 ms trên GPU)**:
   - Lấy mẫu có hoàn lại `t_idx = torch.randint(0, valid_t, (B,), device=dev)`, `e_idx = torch.randint(0, E, (B,), device=dev)` (xác suất trùng ở `R=1M, B=2048` chỉ `0.10%`, nhanh hơn `300×` so với `np.random.choice(replace=False)` mất ~15 ms trên CPU).
   - Tái tạo `next_obs` không phân nhánh bằng 3 lần gather + `torch.where(k==1, ring_next, torch.where(k==0, pend_next, spar_next))`.
   - Tái tạo `one_hot = F.one_hot(destination[t_idx, e_idx].long(), 8).to(torch.float32)`, `state = obs.flatten(1)`, `next_state = next_obs.flatten(1)`, `alive_mask = obs[..., 9] > 0.5` hoàn toàn trên GPU (zero-copy view cho `state`).

---

## 4. Đặc tả Zero-Sync Warp-CUDA Interop & Tối ưu PyTorch `sm_75` (FP32)

### 4.1 Loại bỏ toàn bộ >100 điểm đồng bộ CPU–GPU trong vòng lặp hiện tại

Đã xác minh trực tiếp các nút cổ chai nghiêm trọng trong `work_v394_v2`:
1. **Cổng khóa CPU (`v380_neighbor82_schema.py:116`)**: Hiện chặn `world_device != 'cpu'`. **Điều kiện tiên quyết bắt buộc**: Vượt qua bài kiểm tra **CPU-vs-CUDA Warp Parity Gate** cho `OneHopWorldV365` (sai số FP32 trong ngưỡng chuẩn, không `overflow`), sau đó mở khóa `world_device='cuda:0'`.
2. **Dùng chung CUDA Stream (`wp.to_torch`)**: Khởi tạo `OneHopWorldV365(..., device='cuda:0')` trên cùng stream `wp.stream_from_torch(torch.cuda.current_stream())`. Mọi `wp.to_torch(...)` / `wp.from_torch(...)` chỉ bọc con trỏ VRAM (**0 byte copy qua PCIe**).
3. **Di chuyển toàn bộ pipeline quan sát/năng lượng/phần thưởng lên GPU**: Chuyển `hop_observation95_v365`, `compact_peer_distance_v370`, `prune_fixed_radio_obs_v376`, `decompose_step_energy_v386`, `gcs_information_gain_v387`, `compose_information_reward_v393` sang PyTorch CUDA/Warp. Tính `obs` **1 lần/bước** (tái sử dụng `next_obs` cho env chưa `done`, bỏ tính lặp 2 lần).
4. **Auto-Reset không điều kiện trên GPU & Vá lỗi 9,216 `.numpy()`**:
   - Bỏ nhánh host `if bool(done.any()):` — gọi `world.auto_reset_gpu()` vô điều kiện mỗi bước (kernel Warp tự thoát sớm ở `done[e] == 0`).
   - Vá `one_hop_episode_metrics_v383.py:24-33` (hiện gọi `.numpy()` 9 lần trong vòng lặp `for e in np.flatnonzero(done):` gây **9,216 lần copy D2H** khi 1,024 env cùng chạm `H=1000`!): tích lũy toàn bộ chỉ số vào tensor GPU (`int64`/`float64`), chỉ đồng bộ về CPU **1 lần mỗi `log_interval = 250–1,000` bước**.
   - Khai phá nhiễu (exploration noise) giữ trên GPU qua `torch.where(done, new_scale, scale)` (mẫu FastTD3).

### 4.2 Tối ưu hóa Learner FP32 trên Turing `sm_75` (Không TF32)

| Kỹ thuật tối ưu | Chi tiết triển khai chuẩn trên T4 (`sm_75`) | Tác động thực tế | Bảo toàn FP32? |
|---|---|---|---|
| **1. Gộp 6 Actor & 12 Critic thành `torch.bmm`** | Thay vòng lặp `for i in range(6)` bằng trọng số 3D `(6, in, 256) → (6, 256, 256) → (6, 256, out)` và `(12, q_in, 256) → ... → (12, 256, 1)`. *(Hoặc dùng Shared-Param Team Critic giảm 3.94× FLOPs nếu Track 1 chốt kiến trúc chia sẻ).* | Giảm **4.5×–6×** số lần launch GEMM; đẩy SM occupancy từ ~15% lên >50%. | **Có (100%)** |
| **2. `Adam(..., fused=True)` + `set_to_none=True`** | Gộp thành **1** `Adam(fused=True)` cho Actor và **1** cho Critic (thay 12 optimizer rời). Gọi `zero_grad(set_to_none=True)`. | ~144 kernel rời → **2 multi-tensor CUDA kernels** (~3× nhanh hơn). | **Có (100%)** |
| **3. `torch._foreach_*` Polyak EMA** | Thay vòng lặp 36–108 lệnh `.lerp_()` bằng `torch._foreach_mul_(tgt, 1.0 - tau)` + `torch._foreach_add_(tgt, src, alpha=tau)`. | 36–108 launch → **2 kernels** (<0.05 ms). | **Có (100%)** |
| **4. Đóng băng Critic khi cập nhật Actor** | Đặt `critic.requires_grad_(False)` trước backward của Actor, bật lại sau (mẫu FlashSAC). | Cắt ~33% FLOPs backward bước Actor, an toàn CUDA Graph. | **Có (100%)** |
| **5. `torch.compile(mode="reduce-overhead")`** | Biên dịch `update_critic` và `update_actor` (Triton fusion + CUDA Graphs với `torch.compiler.cudagraph_mark_step_begin()`). Bỏ toàn bộ `bool(...any/all())`, `error_if_nonfinite=True`, và bỏ lượt forward thừa ở `hybrid_matd3_v344.py:325-327`. Thay kiểm tra `active_agent` bằng mask không phân nhánh `active_sum.clamp_min(1.0)`. | Tăng tốc **2.5×–3.5×** tổng bước cập nhật (`~45 ms → 12.5–17.0 ms/update`). | **Có** (ép `float32_matmul_precision='highest'`) |

### 4.3 Dự báo Hiệu năng Thực tế (Calibrated End-to-End Throughput, `E=1024, B=2048, U=4`)

| Cấu hình | Bước Env (`E=1024`) | Replay + Loop | Learner (`U=4`) | Tổng / Bước vector | Tốc độ (env-steps/s) | 20,000 bước (20.48M tr) | Tăng tốc thực tế |
|---|---:|---:|---:|---:|---:|---:|---:|
| V365 thuần CPU (mặc định) | ~300 ms | ~25 ms | ~8,000 ms | ~8,325 ms | ~123 sps | ~46.3 giờ | 1.0× |
| V365 hiện tại (CPU World + CUDA Learner) | ~300 ms | ~35 ms | ~180 ms | ~515 ms | ~1,988 sps | ~2.86 giờ / seed | 16× |
| **Tối ưu 1× T4 (Independent 6A+12C)** | **5–35 ms*** | **~0.5 ms** | **~58 ms** (4×14.5) | **~64–94 ms** | **10,900–16,000 sps** | **~21–31 phút / seed** | **5.5×–8.0×** vs hiện tại (**89×–130×** vs CPU) |
| **Tối ưu 2× T4 Mode A (2 Parallel Seeds)** | 5–35 ms | ~0.5 ms | ~58 ms (×2) | ~64–94 ms (×2) | **21,800–32,000 agg.** | **~21–31 phút / 2 seeds** | **11×–16×** tổng thể |

*\*Dải `5–35 ms` cho Warp GPU `E=1024` phụ thuộc mật độ gói MAC thực tế của Neighbor82; nếu dùng `U=8`, Learner chiếm ~116 ms/bước (áp đảo thời gian tổng).*

---

## 5. Đặc tả Đánh giá Song song trên GPU (Vectorized GPU Eval & Testing)

1. **Vá ngay 3 lỗi đã xác minh trong `scripts/gpu/evaluate_terminal_pdr_v394.py`**:
   - **L22**: Gỡ giới hạn `envs <= 64` và cho phép `device='cuda:0'`.
   - **L26–28 (Lỗi khởi tạo kép)**: Hiện gọi `make_one_hop_world_v365(...)` (chạy đủ `reset()` + 600ms HELLO warmup) rồi vứt bỏ để tạo lại `OneHopWorldV365(replace(initial.params, horizon=horizon))` — lãng phí **2× thời gian khởi động & 2× bộ nhớ**. Sửa để truyền `horizon` trực tiếp ngay từ đầu.
   - **L35–42 (Cấp phát thừa + `2H` host syncs)**: Cấp phát trước 2 tensor tĩnh `dst_gcs` và `dst_silent` trên GPU; tích lũy `overflow_any |= (overflow != 0).any()` trên GPU và chỉ đọc kết quả **1 lần duy nhất** sau vòng lặp `horizon` (thay vì `2H = 2,000` lần).
2. **Hai chế độ Vectorized GPU Eval chuẩn**:
   - **Trong lúc huấn luyện (Inline / Mode B Async Eval)**: Giữ 1 `OneHopWorldV365` bền vững với **`E_eval = 128` hoặc `256`** (`~183–366 MiB` VRAM tại `q_cap=200`), chạy `@torch.inference_mode()` không có `.item()` trong vòng lặp `H=1000` → hoàn tất Val100 + Terminal PDR trong **~3–6 giây** (nhanh hơn **~50×–80×** so với 3–6 phút trên CPU).
   - **Hậu huấn luyện (Checkpoint Sweep & Held-Out Test1000)**: Cấp phát 1 thế giới bền vững **`E_eval = 1024`** (`1.466 GiB` VRAM tại `q_cap=200`):
     - **Paired Batched Val100 (10 checkpoint cùng lúc)**: Chia `1024` env thành **10 nhóm × 100 env** khởi tạo **cùng 100 seed validation**, gộp trọng số 10 checkpoint thành tensor `(10, 6, ...)` chạy 1 lượt duy nhất (**~3 giây/checkpoint khấu hao**, đảm bảo chọn lọc có ghép cặp 100%).
     - **Held-Out Test1000 trong 1 lượt rollout**: Dùng slot `0..999` cho 1,000 seed Test1000 (ẩn slot `1000..1023`), hoàn tất toàn bộ 1,000 tập trong **~10–35 giây** (thay vì 10–30 phút tuần tự).

---

## 6. Kiến trúc Đa GPU Chốt cho Kaggle 2× Tesla T4

Vì toàn bộ stack (`E=1024, R=1,000,448 FP32, B=2048, q_cap=200`) chỉ tốn **`5.56 GiB` (37% của 1× T4)** và 2 GPU chỉ nối qua **PCIe Gen3 không NVLink**:

1. **Mode A — 2× Parallel Independent Seeds (MẶC ĐỊNH CHO PRODUCTION)**:
   - Chạy 2 tiến trình OS độc lập (`CUDA_VISIBLE_DEVICES=0` và `CUDA_VISIBLE_DEVICES=1`) để tránh tranh chấp Python GIL và Warp CUDA stream.
   - Mỗi GPU chạy 1 seed độc lập (hoặc 1 cấu hình ablation, ví dụ `MATD3` vs `MASAC` hoặc 2 chế độ công suất) với `5.56 GiB` VRAM/GPU.
   - **Hiệu quả**: **~1.98×–2.00×** thông lượng thực, **0 byte/step qua PCIe**, tối ưu tối đa giới hạn phiên 12 giờ của Kaggle.
2. **Mode B — GPU 0 Train + GPU 1 Async Vectorized Eval (CHẾ ĐỘ THỬ NGHIỆM NHANH 1 SEED)**:
   - GPU 0 (`5.56 GiB`) train liên tục không dừng; mỗi `eval_stride` bước gửi riêng trọng số 6 actor (**chỉ `2.11 MiB`**, <0.3 ms bất đồng bộ) sang GPU 1 (`~1.8 GiB`, `E_eval=128`) để chạy Val100 + Terminal PDR + ghi checkpoint đĩa.
3. **Loại bỏ dứt khoát**:
   - **Ngưng dùng Dual-GPU Split (V203/V204)** (`GPU0=World`, `GPU1=Replay+Learner`): Chỉ sinh ra cho schema cũ `553D`; với Neighbor82 `90D` nó gây lãng phí truyền PCIe `4.5 MiB/step` và bỏ phí năng lực tính toán của GPU 0.
   - **Cấm dùng PyTorch DDP**: AllReduce `3.23M × 4 B = 12.9 MB` gradient qua PCIe Gen3 mỗi `14.5 ms` tốn thêm ~2.5–4.0 ms (20–35% overhead) trên MLP nhỏ `256×256`, hiệu suất mở rộng rất kém.
