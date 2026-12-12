# V394 — TRACK 3: Kaggle 2×T4, strict FP32 E1024 · replay 1M · batch2048

> Bản phát hành sau Track1 (`72147009...`), triển khai **Track3** dựa trên chính ZIP nguồn 2+1 người dùng cung cấp. Đã sửa và thử CPU trên Sandbox. **Chưa chạy GPU Kaggle/Clore; không được nâng CPU pass thành CUDA PASS.** Active routing Neighbor82, DSDV chỉ có mã legacy/đối chứng, không khôi phục production DSDV.

## 1. Yêu cầu, các thành phần đã triển khai

| Thành phần | Khóa cấu hình / cài đặt | Tình trạng |
|---|---|---|
| 2× Tesla T4 | `dual_seed`, 2 tiến trình, `CUDA_VISIBLE_DEVICES=0` và `1`, mỗi tiến trình dùng `cuda:0` trong namespace riêng | Lệnh/process/env đã test mock CPU; chưa chạy T4 |
| World | V394 `make_one_hop_world_v365` Neighbor82, HELLO82, 6 UAV/7 radios, 15 targets, DS20×20, map1000, q_cap200, horizon1000 | World thật CPU smoke; CUDA chưa xác minh |
| Actor/cập nhật | `CanonicalMATD3FP32`/`CanonicalMASACFP32` từ ZIP người dùng; không tự thay thế `HybridMATD3V344` cũ | 5 CPU contract tests, từng model chạy World thật; chưa xác minh parity BenchMARL độc lập |
| Obs/actions | `compact90`, continuous XY + 2 công suất RF (cont4), 8 recipient actions 0=Silent/1-6 peer/7=GCS; công suất thực `.025..0.1 W` | CPU runner/test PASS |
| Replay | `GpuRingReplayFP32`, FP32 strict, `(T=977,E=1024,N=6,D=90)`, B=2048, `boundary_cap=32768` | 5 RED trước → 5 GREEN sau; sampleable đủ 1,000,448 dưới điều kiện ranh giới hợp lệ |
| Kết thúc episode | `terminated` riêng `truncated`; lưu pre-reset `next_obs` vào boundary slots; riêng frontier vào `pending_next` | CPU bit-exact wrap-around & checkpoint test PASS |
| GCS/reward V394 | Reward Zhang oracle `zhang_oracle_v392` + GCS information, MAC retry và radio energy funded với idle exemption | RED trước → GREEN sau, 26 tests reward+trainer PASS; PDR test là controlled không phải policy |
| Evaluation | vectorized Warp/Synthetic, Mode B async GPU1 option; controlled terminal PDR tách biệt | CPU verified; GPU/B eval và policy PDR chưa được chứng minh |
| CUDA safety | GPU device preflight, 3GiB không đo dự phòng, same Warp/Torch stream prototype, GPU-only opt-in validation fast path | Kiểm tra logic CPU; **chưa kiểm race, profiling, OOM trên GPU** |
| Checkpoint | model/optimizer `.pt` + JSON manifest, tách seed; full ring có state_dict/load_state_dict | CPU PASS; **không lưu replay/World/RNG vào checkpoint model → không resume chính xác** |

## 2. Công thức RAM/VRAM (chỉ layout, KHÔNG đo GPU)

- `E=1024`, `T=977` → `E*T=1,000,448` ô transition (bản ZIP nguyên thủy mặc dù cấp phát >1M nhưng chỉ sample T-1 → 999,424; đã sửa để sample frontier bằng `pending_next`).
- **Replay FP32 exact tensor-layout** (N6,obs90,cont4,disc8,F32768): **2,348,228,628 bytes = 2.186958 GiB**. Bản gốc nêu 2.185GiB; số mới gồm `pending_next` và unique per-env sink slots, scalar tensors.
- **Radio SoA q_cap=200** từ trực tiếp `backing_bytes_per_environment_v67(6,20,q_cap=200,k_entries=62,pending_window=1)` = **1,508,738 B/env**, ×1024 = **1,544,947,712 bytes = 1.438845 GiB**.
- Hai nhóm trực tiếp đo bằng công thức shape/dtype: **3,893,176,340 bytes = 3.625803 GiB/GPU** (không bao gồm tất cả mission World buffers, overhead PyTorch CUDA context, module/Adam activations, Warp JIT, reserved memory & fragmentation, eval World).
- Cổng `t4_fp32_memory_preflight_v395.py` cộng thêm **3.0 GiB dự phòng chưa đo**, yêu cầu tổng `7,114,401,812 bytes ≈ 6.625803 GiB` trước khi cấp phát, kiểm tra `torch.cuda.mem_get_info(cuda:n)` ở driver thật và `safety_fraction=.85`. Đây là **điều kiện cần, không đủ**; 5.557GiB trong ZIP input chỉ là ước tính, không phải GPU result.
- Sandbox thật có ~3.1GiB RAM available, 0 NVIDIA devices. **Không cấp phát replay 1M trên CPU**, tránh làm nghẽn máy người dùng. Toàn bộ test dùng ring nhỏ và estimator shape chính xác.

## 3. Từng lỗi phát hiện và sửa RED → GREEN

| Lỗi phát hiện bằng mã nguồn/test | Thử RED trước | Bản sửa / GREEN | Giới hạn |
|---|---|---|---|
| Frontier T-1 bị loại khỏi sampling | `RED_REFERENCE_REPLAY_CPU.log` | `pending_next` + T sampleable trong `gpu_ring_replay_1m_fp32.py`, `GREEN_REPLAY_STAGE1_CPU.log` | F32768 không bảo đảm tất cả boundary lịch sử nếu live boundary churn >F |
| Boundary sink cùng 1 slot bị ghi nhiều E ở CUDA | Inspect source; test memory/readback CPU | Dùng mỗi env 1 sink độc lập, kiểm tra byte estimator | CUDA concurrent scatter chưa test trên T4 |
| FP16 bị tự động cast sang FP32 | `RED_REFERENCE_REPLAY_CPU.log` | Fail closed chỉ nhận `torch.float32`, bit-exact int32 view | Không dùng FP16/AMP |
| Replay không có state_dict để kiểm checkpoint | `RED_REFERENCE_REPLAY_CPU.log` | ring `state_dict/load_state_dict` CPU snapshot + shape/dtype guard | Full trainer checkpoint chưa tích hợp World/replay/RNG |
| Launcher mặc định Synthetic thay vì World thật | `RED_RUNNER_CPU.log` | Bắt buộc real World production, Synthetic chỉ `--self-test` | World GPU chưa test |
| Factory khởi tạo 2 Warp Worlds để đổi horizon | `RED_RUNNER_CPU.log` | `horizon` opt-in factory trước initial reset, 1 world init | CPU PASS |
| Import sai Compact90, swallow exception → obs95 | `RED_RUNNER_CPU.log` | import đúng `compact_actor_obs_v370.compact_peer_distance_v370`, không swallow; obs90 thật | CUDA obs/mask parity cần gate |
| Power 0.5W trong Track3 reference | Inspect source và kiểm output | Kẹp max `.1W` tại adapter, theo V394 Neighbor82 learning baseline | Công suất max là lựa chọn khoa học ở baseline, không khẳng định tối ưu |
| Track3 raw mission reward khác V394 trainer | `RED_REWARD_SEMANTICS_CPU.log` | Sử dụng `compose_information_reward_v393` + GCS gain, funded radio, idle và retry thật | `zhang_oracle_v392` only; không chứng minh parity tuyệt đối mọi episode/traces |
| Terminal PDR evaluator tốn 2 World + `.numpy` mỗi step | Compare before/after | tạo 1 World, tích lũy overflow/done on-device, đọc 1 lần cuối; 13 CPU PASS | Controlled 24/24 không phải policy held-out PDR |
| GPU fast path gây host-sync khi validate nhiều tensor | Inspect Track1 D5-02 | Bổ sung `strict=False` opt-in khi dùng GPU cho HELLO/DATA/ACK checks, CPU strict giữ nguyên, diagnostics gom đến log boundary | Warp/obs internals vẫn có thể sync, CUDA nặng chưa đo; input NaN có thể làm lỗi trước log |
| Kịch bản 2 GPU không có cổng VRAM | CPU memory test | exact replay+network estimator, `require_free_vram` fail-closed | Không đo VRAM/hardware |
| Mode A thiếu chứng cứ process pin/seed | CPU mock test | `test_t3_14`: verify đúng GPU 0/1, seed44/45, child `cuda:0`, model dirs tách | Không chứng minh thông lượng ~2× |
| Model checkpoint không rõ resume | CPU smoke/test | manifest `exact_resume_supported=False`, no overwrite, save optimizer | Không lưu replay+World, không training resume bitwise |

## 4. CPU evidence & nghiệm thu

- `audit/track3/FINAL_TRACK1_PLUS_TRACK3_SELECTED_CPU_REGRESSION.log` **458 PASSED, 144 SUBTESTS PASSED, 0 FAILED** trên bộ test được chọn, vẫn giữ nguyên D1–D5/Track1 regressions.
- `audit/track3/REFERENCE_5_CONTRACTS_UPDATED_CPU.log` **5 PASS** MATD3/MASAC và replay gốc sau cập nhật hợp đồng sampleable.
- `audit/track3/RED_REFERENCE_REPLAY_CPU.log` **5 FAIL** trước sửa theo test mới, `GREEN_REPLAY_STAGE1_CPU.log` **5 PASS** sau sửa.
- `audit/track3/RED_RUNNER_CPU.log` lỗi startup/Compact90 → `GREEN_RUNNER_STAGE1_CPU.log` 7 PASS.
- `audit/track3/RED_REWARD_SEMANTICS_CPU.log` thưởng sai theo V394 → `GREEN_V394_REWARD_CPU.log` 26 PASS.
- `audit/track3/GREEN_TERMINAL_PDR_CPU.log` 13 PASS và JSON before/after exactly equal: seed44, E2, horizon26, 24 DATA GCS offered/received, PDR 100% trong kịch bản **stationary controlled**, 2 episode complete. Không được dùng con số này làm PDR MATD3/MASAC.
- `audit/track3/REAL_NEIGHBOR82_MATD3_CPU_SMOKE_FINAL.log`: World Neighbor82 thật, `E=2,T=8,B=4,outer_steps=5, 10 transitions, 4 learner updates`, hoàn tất.
- `audit/track3/REAL_NEIGHBOR82_MASAC_CPU_CHECKPOINT.log`: tương tự MASAC, 4 updates + policy checkpoint, manifest xác nhận `exact_resume_supported=False`.
- `audit/track3/GREEN_DUAL_SEED_CHECKPOINT_CPU.log` **15 PASS** (5 baseline +10 trainer), trong đó 2 fake-process/CPU checkpoint tests mới.
- `audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json`: số byte xuất thẳng từ API shape, không cấp phát 1M.
- `audit/track3/TRACK1_GPU_GATE_CPU_SMOKE_RECHECK.log` **CPU_SMOKE_PASS**, CUDA device driver absent, **không thể kết luận CUDA parity**.
- `notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb`: 13 cell, source code cell cú pháp Python parse PASS, GPU chưa chạy.

### Chưa xong / không được xem như hoàn tất

1. **CUDA MAC/PHY parity**: chưa có NVIDIA driver trong Sandbox, chưa chạy `cuda:0/1`, D4-02/D4-08/D5-17 upstream trace/ACK order vẫn cần GPU tests.
2. **Kaggle/Clore 2×T4 VRAM + throughput thật**: 0 GPU samples. Không khẳng định 5.557GiB, 1.98–2.00× speedup hay >=20k episodes.
3. **D5-02 toàn bộ sync**: chỉ sửa và/hoặc loại một phần CPU readbacks; GPU profiler/host stall remains. Core World vẫn có thể sync khi ghi thống kê, loss checks, Warp `wp.to_torch`, context, eval worker.
4. **Tỷ lệ mất gói PDR held-out của policy học**: generic vectorized evaluator có return/GCS chosen count, **chưa nghiệm thu terminal matured-PDR thật với actor policy**. Bài PDR 24/24 stationary là kiểm soát protocol.
5. **Boundary ring F32768**: quá nhiều ended transitions hơn cap trong T-window có thể invalid hoá 1 số mẫu. Loss masking bằng `valid_mask` bảo vệ học sai nhưng không được gọi hoàn toàn lossless; cần theo dõi tỷ lệ invalid/resampling trên GPU.
6. **Checkpoint exact resume**: model/optimizer saved; World/RNG/replay chưa saved trong cùng pipeline. Ring có state_dict độc lập, chưa kết nối full simulator checkpoint/optimizer replay training restoration.
7. **MASAC action geometry**: baseline MASAC reference chủ ý `project_xy=False` để giữ TanhNormal log-Jacobian; World có thể áp vật lý chiếu vòng, cần làm ablation behavior-policy support trước khi công bố parity MAPPO/MATD3/MASAC.
8. **Mode B async_eval, CUDA Graph/torch.compile, mixed-stream**: code cấu trúc có nhưng chưa có GPU tests; để optional, không mặc định tuyên bố chạy đạt hiệu năng.
9. **Scientific code provenance**: MATD3/MASAC canonical modules được nhập từ ZIP người dùng, CPU contracts PASS; chưa audit độc lập đầy đủ với commit BenchMARL/FastTD3/FlashSAC. Track2 độc lập chưa được đánh dấu hoàn thành.
10. **Legacy V386 UQ8.8 eta=0**: có test cũ FAIL được lưu trong báo cáo Track1 `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log`; không sửa riêng ở Track3, không nói toàn repo đã PASS.

## 5. Cách tái hiện

### Trên Sandbox CPU (dùng buffer nhỏ)

```bash
cd /home/aduy/Downloads/UAV_NETWORK_V394_TRACK3_KAGGLE_FP32_20261211
export PYTHONPATH=.:src:research/zhang_xue/src
python -m pytest -q baselines_clean/test_baselines_and_replay.py tests/test_v395_track3_*.py
python -m audit.track3.t4_fp32_memory_preflight_v395
python -m baselines_clean.fast_train_eval_2xt4 --mode single_gpu --device cpu --use-warp-world --algo matd3 --num-envs 2 --replay-steps-per-env 8 --batch-size 4 --outer-steps 5 --warmup-outer-steps 2 --horizon 20 --eval-interval 0 --eval-envs 0
```

### Kaggle GPU T4×2 sau khi kết nối và cài `requirements.txt`

1. Mở notebook `notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb`; bật GPU T4 x2, upload ZIP release này làm Input Dataset.
2. Cài `python -m pip install -r requirements.txt`, test `torch.cuda.is_available() && wp.is_cuda_available()` và `torch.cuda.device_count() >= 2`.
3. Chạy pytest CPU, VRAM preflight `python -m audit.track3.t4_fp32_memory_preflight_v395 --device cuda:0` và tương tự `cuda:1`.
4. Chạy cổng `python audit/track1/kaggle_2xt4_parity_gate_v395.py --device cuda:0 --expected-gpus 2 --json-out parity.json`; nếu FAIL, **dừng tại đây, không huấn luyện**.
5. Nếu gate PASS, notebook gọi `--mode dual_seed --num-envs 1024 --replay-steps-per-env 977 --batch-size 2048 --utd 2 --seed 44 --seed2 45`. Mode B chưa được nghiệm thu.

### Clore (chỉ hướng dẫn, chưa thực thi)

```bash
nvidia-smi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch, warp as wp; print(torch.cuda.is_available(), wp.is_cuda_available(), torch.cuda.device_count())"
export PYTHONPATH=.:src:research/zhang_xue/src
python -m audit.track3.t4_fp32_memory_preflight_v395 --device cuda:0
python audit/track1/kaggle_2xt4_parity_gate_v395.py --device cuda:0 --expected-gpus 1
```

Lưu ý Clore 1 GPU không thể chạy Mode A 2 GPU; dùng Mode `single_gpu` trước. Không có network/API key/driver Clore nào được sử dụng trong tác vụ này.

## 6. Bản gốc và liên kết hồ sơ

- ZIP gốc người dùng: `audit/track3/reference_input/V394_GPU_2xT4_FP32_MATD3_MASAC_AND_REMAINING21_FIXES_20261211.zip`, SHA256 `c835de998fe5e92a0244c48ffc1d4e5aee2311bc2bac625a6ce95ceb307672a9`.
- `audit/track3/reference_input/track3_adjudicated.md` và bản code replay/trainer/test nguyên thủy copy từ ZIP, **không bị ghi đè**, để so RED/Green.
- Source mới: `baselines_clean/` (độc lập trong repo), mã khung V394 gốc vẫn là `scripts/gpu/train_one_hop_power_v365.py` + `uav_network/algorithms/`.
- Các lỗi gốc Miền 1–5 + Track1: `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`, `audit/track1/TRACK1_21_ADJUDICATED_REPORT_VI.md`, toàn bộ `audit/domain1`…`audit/domain5`.
- `RELEASE_METADATA.json`, `SOURCE_SHA256_MANIFEST.txt`, `SOURCE_GIT_TRACKED_PATHS.txt` trong gói ZIP kiểm tra source/commit/toàn vẹn. Full source + 136 UavNetSim upstream files; không kèm `.git` lịch sử object và `.pt` training checkpoints.
