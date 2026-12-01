# V193 — 2 GPU × 4.096 Warp environments / 100 episodes cho mỗi actor checkpoint

## Mục tiêu và phạm vi

Nhánh: `experiment/v193-dual-gpu-8192-checkpoint-pool-20261201`, kế thừa V192 shared actor + V191 raw TRAINING/EVAL telemetry.

- **GPU 0** chạy môi trường địa phương 1–4.096, **GPU 1** chạy môi trường địa phương 1–4.096 (đánh số toàn cục 4.097–8.192).
- Mỗi checkpoint được 100 environments/100 episode **thực**, không lấy mẫu từ mean hay dữ liệu nội suy. Mỗi GPU nhận **tối đa 40 checkpoint một wave**, 4.000 active envs + 96 unused env slots. Các checkpoint còn lại sẽ được phân vào wave tiếp theo.
- Hai tiến trình Warp riêng **chạy đồng thời** trên CUDA `cuda:0` và `cuda:1`; không chạy tuần tự trên cùng một GPU. Thêm `torch.cuda.set_device()` trước khi khởi tạo Warp để cố định thiết bị CUDA của từng worker.
- Cơ chế dùng lại `scripts/gpu/v174_checkpoint_pool_eval.py`; chỉ thêm orchestrator `scripts/gpu/v193_dual_gpu_pool_eval.py`. Không sửa kịch bản V157, reward, PHY/MAC, shield, số action XY, actor/critic optimizer hoặc cài đặt RNG trong mô phỏng.

## Ví dụ ánh xạ 51 actor snapshots (Val100 V183 làm ví dụ)

| Device | Checkpoint | Local env slots | Global env slots | Episodes |
|---|---|---|---|---|
| GPU 0 | 1 | 1–100 | 1–100 | 100 |
| GPU 0 | 2 | 101–200 | 101–200 | 100 |
| GPU 0 | 40 | 3.901–4.000 | 3.901–4.000 | 100 |
| GPU 1 | 41 | 1–100 | **4.097–4.196** | 100 |
| GPU 1 | 42 | 101–200 | 4.197–4.296 | 100 |
| GPU 1 | 51 | 1.001–1.100 | 5.097–5.196 | 100 |

Với 51 checkpoints, 40 model ở GPU0 và 11 model ở GPU1 chạy **song song một wave**, tổng 5.100 episode pool thực; GPU0 có 96 slots chưa dùng và GPU1 có 2.996 slots chưa dùng. Vẫn khởi tạo world capacity 4.096 trên mỗi GPU. Với đúng 80 checkpoints: 40 trên GPU0 + 40 trên GPU1, tổng 8.000 episodes; còn 96 slots mỗi GPU không chia được thành nhóm 100. Với 81 checkpoint: 80 ở wave 1, checkpoint 81 ở wave 2.

**QUAN TRỌNG VỀ TÍNH KHOA HỌC:** cách phân nhóm này là **UNPAIRED** vì checkpoint 1 và checkpoint 2 chạy trên các nhóm world/lane khác nhau (cả giữa hai GPU). Mọi giá trị ở `diagnostic/unpaired_pool/*` đều **không dùng để lựa chọn best model**. Phần paired Val100 (cùng một seed-bank/100 world cho mọi checkpoint) và held-out Test1000 vẫn giữ nguyên, là nguồn chọn model khoa học. Dual GPU pool chạy **SAU** Val100+Test1000 như một chẩn đoán bổ sung. Nếu muốn dùng 8.192 worlds cho *paired* model selection, phải có thiết kế tái lập đúng cùng 100 world/seed ở mọi checkpoint, không thể chỉ gán 100 lanes liên tiếp.

## Sử dụng trong fullflow Kaggle T4×2

Notebook mới:

`/home/aduy/Downloads/UAV_V193_E4096_B8192_DUAL_GPU8192_EVAL_POOL.ipynb`

```python
SHARE_ACTOR_PARAMETERS = True  # V192 shared actor
DUAL_GPU_POOLED_EVAL = True    # V193 extra UNPAIRED two-GPU pool
RUN_FULL_FLOW = False         # Dry-run mặc định, phải chủ động bật mới thuê/chạy GPU
```

Các flag CLI tương ứng:

```bash
python scripts/gpu/v176_deferred_launch.py \
  --algorithm matd3 \
  --parameter-sharing \
  --dual-gpu-pooled-eval \
  --offline-ok
```

Dùng `--execute` trên GPU với xác thực W&B/HF và resource preflight; nếu thiếu `cuda:0` hoặc `cuda:1`, launcher **fail trước TRAINING**. Luồng chạy khi bật gồm: TRAINING → Actor100 → Val100 paired → chọn best → Test1000 → 2x4096 unpaired pool → `complete.marker` → HF/W&B finalization.

Chạy riêng sau training từ một bank hoàn chỉnh, ví dụ:

```bash
python scripts/gpu/v193_dual_gpu_pool_eval.py \
  --actor-bank /path/to/run/actors \
  --algorithm matd3 --eval-seed 344044 \
  --output /path/to/run/result.dual_gpu_pool.json
```

Xem phân công trước khi chạy GPU: thêm `--dry-run`. Có thể dùng `--smoke-steps 8 --allow-incomplete-smoke` trên GPU để thử hai worker thật; khi đó kết quả ghi rõ `INCOMPLETE_SMOKE`, **không** được công bố là Val100.

## Dữ liệu và biểu đồ

- `result.dual_gpu_pool.json`: báo cáo đầy đủ, SHA checkpoint, số episodes, 100 episode metrics mỗi checkpoint, round/gpu/local/global slots, lỗi nếu có.
- `result.dual_gpu_pool.jsonl`: **1 row/checkpoint**, chứa toàn bộ 100 episode records **đúng thứ tự kết thúc**, kèm `episode_env_slot_local_1based`, `episode_env_slot_global_1based`, `episode_completion_vector_step` và `episode_termination_reason_mask`, giúp truy vết chính xác kết quả thuộc world nào trên GPU nào.
- `result.dual_gpu_pool.round0.gpu0.json`, `.gpu1.json`: kết quả raw mỗi GPU; `.log`: log riêng để kiểm toán hoặc xem lỗi.
- Pipeline V176/HF/W&B đã thêm stream `dual_gpu_pool`; HF lưu immutable ZIP có checksum/offset như các stream TRAINING/EVAL khác. W&B ghi riêng `diagnostic/unpaired_pool/return_mean`, `diagnostic/unpaired_pool/gcs_delivery_pct_mean`, `diagnostic/unpaired_pool/team_coverage_pct_mean`, `time/eval_checkpoint_index` và các metric gốc khác. Các biểu đồ paired `validation/*` giữ nguyên.
- Đừng cộng/chèn số liệu pool unpaired vào 51 paired-Val100 checkpoints. Mặc dù số episodes bằng nhau, điều kiện so sánh khác nhau.

## Kiểm tra

- CPU planner unit tests: phân phối 1, 40, 41, 51, 79, 80, 81, 82, 100, 161 checkpoints; index tuyệt đối 1..8192; không chồng lấn, không thiếu checkpoint, không dùng partial96 làm 100.
- CPU verifier: từng worker đúng device/seed/path SHA, **exact 100 episodes**, từng metric summary khớp raw; sai lệch fail closed.
- Kiểm tra W&B/HF archive stream và kế hoạch fullflow Val100/Test1000 không đổi.
- Không được coi CPU tests là GPU validation. GPU0/1 concurrent Warp throughput, VRAM peak và H1000 complete status cần chạy smoke và sau đó fullflow trên GPU T4×2 / Vast 2 GPU thật.
