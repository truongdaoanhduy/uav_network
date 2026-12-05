# V255 — MATD3 Actor: Linear–BN–ReLU–Linear–BN–ReLU–Linear–Tanh

**Chỉ đổi Actor MATD3 của `canonical_continuous`**, không đổi MATD3 vanilla, MASAC, V248 one-BN/scale, centralized twin Critics, TD3 replay/action/reward, hoặc scenario V254 (20 công trình, 40 target, 7 blackout, 6 UAV, 1200-step horizon). Không cần sửa 549D observation từ environment: encoder của learner sử dụng thêm 1 alive flag và 3 communication-mask flags, tổng **553D mỗi UAV**.

Cấu trúc 6 Actor độc lập:

```
Linear(553, 256)
BatchNorm1d(256, affine=True, track_running_stats=True)
ReLU()
Linear(256, 256)
BatchNorm1d(256, affine=True, track_running_stats=True)
ReLU()
Linear(256, 2)
tanh()  # áp ngoài actor, ở hàm act_batch/update của MATD3 canonical
```

Không có BatchNorm ở linear cuối, **không có ×1/16** như V248. Critics Q1/Q2 giữ nguyên Linear/ReLU/Linear/ReLU/Linear scalar. Actor BN chỉ dùng batch statistics khi trễ TD3 actor-update (d=2, batch≥2). Khi rollout/eval và target bootstrap, dùng running statistics bằng `eval()`; chỉ sau mỗi delayed actor update sao chép BN buffers sang target actor, còn trọng số/affine dùng Polyak tau=0.005 như canonical. Đầu ra tanh trong [-1,1]. Bởi dùng BatchNorm, đây là **MATD3 + Actor hidden-BN** (ablation), không gọi mạng vanilla nguyên gốc. Định dạng checkpoint riêng: `v255_matd3_actor_hidden_bn_v1`; `MATD3ActorHiddenBN.load(path, device=...)` nạp model-only.

## Cấu hình chạy hiện tại trên `main` (V261: 1.024 env / batch 2.048)

Script `scripts/experiments/v255_matd3_actor_hidden_bn/reproduce.sh` hiện dùng `--envs 1024 --batch-size 2048`, giữ `--steps 160`, scenario V254 (40 targets, 20 buildings), `--learning-starts 1024` và các tham số khác. Runner thực tế chỉ update sau khi replay đủ batch, nên batch 2.048 bắt đầu cập nhật **sớm nhất sau 2 vector steps**. Đã chạy kiểm tra GPU **4 vector steps** (RTX 3060, seed 44, 1.024 env / batch 2.048): 4.096 transitions, 3 updates, `integration_pass=true`, `safety_gate_pass=true`, không có lỗi runtime; kết quả `/workspace/v261_smoke_e1024_batch2048_4steps.json`, SHA256 `a2b629aee66e233f144748ff082e1400595df1af5ea50a23e4f62bc0fed882bd`. Đây chỉ là preflight 4 bước; **chưa chạy đủ 160 bước hoặc đánh giá held-out**. Kết quả V255 gốc bên dưới (512 env / batch 256) là lịch sử và không được hiểu là kết quả của 1.024 / 2.048. Benchmark V254 `random20` vẫn dùng cấu hình độc lập, không có batch learner.

## V265: Kaggle T4 ×2, 500K compact FP32, U4, 20.000 episodes

[train_20k.sh](../../scripts/experiments/v255_matd3_actor_hidden_bn/train_20k.sh)
dùng **20.000 completed episodes** làm điều kiện dừng, **không phải
20.000 vector steps**. Vẫn V254: 40 targets, 20 obstacles,
7 blackout, 6 UAV; env=1.024 và batch=2.048; cận trên 24.000 vector
steps để kiểm tra fail-closed. Đọc
[EPISODE_BUDGET_V263.md](EPISODE_BUDGET_V263.md) để phân biệt episode
thực tế, cận trên và giới hạn checkpoint.

V265 cập nhật Replay=524288, storage=compact FP32, U=4,
learning_starts=131072, world GPU0, learner+replay GPU1.
Chi tiết: [KAGGLE_T4_500K_V265.md](KAGGLE_T4_500K_V265.md).

Lượt V262 20.000 vector steps và smoke 160 steps là **lịch sử**.

## Chạy thử V254 rooftop trên Vast

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
python -m pytest -q tests/test_v255_matd3_actor_hidden_bn.py tests/test_v248_matd3_actor_bn.py
python -u scripts/gpu/run_v81_real_rollout.py \
  --algorithm matd3 --matd3-actor-hidden-bn \
  --scenario research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml \
  --learner-config configs/learners/v85_canonical_matd3_masac_baseline.yaml \
  --baseline-mode canonical_continuous --replay-action-mode raw --allow-experimental-physics \
  --world-device cuda:0 --learner-device cuda:0 \
  --seed 44 --envs 1024 --steps 160 --batch-size 2048 \
  --learning-starts 1024 --updates-per-step 1 --replay-capacity 16384 \
  --log-interval 32 --eval-episodes 4 --eval-seed 10044 \
  --save-checkpoint /workspace/v255_matd3_two_hidden_bn_rooftop_s44.pt \
  --output /workspace/v255_matd3_two_hidden_bn_rooftop_s44.json
```

Định dạng checkpoint model-only có thể nạp để đánh giá, nhưng **full-state P02 resume (bao gồm replay/RNG/snapshot)** vẫn bị chặn vì chưa được xác minh với BN. Cấm bật cùng `--matd3-actor-bn` (V248). CLI cũng chặn MASAC và hybrid với flag BN này. Trong config tham chiếu, `actor_batch_norm: false` vì canonical vanilla bị khóa, còn việc bật BN được chọn **bằng class opt-in qua CLI**. Không đổi config vanilla.

## Bằng chứng smoke test (seed 44, NVIDIA RTX 3060, PyTorch 2.7.1, FP32)

- `512 env × 160 vector steps` = 81.920 transition, warmup=1024, **159 critic update** và **79 delayed actor update**. `integration_pass=true`, `safety_gate_pass=true`, `learning_updates_executed=true`.
- Trong 160 vector bước train: `safety_failed=0`, `boundary_collision=0`, `building_collision=0`, `uav_pair_collision=0`; có 3962 `braking_margin_warning` (cảnh báo được ghi lại, **không** phải va chạm đã xảy ra).
- 4 held-out deterministic episodes (mỗi episode 1200 steps, seed 10044): `full40_success=0/4`, GCS target delivery 16.25% trung bình, team legal coverage 27.75%, mean return -229.0, 0 safety failure.
- **Tanh saturation vẫn 60.335%** alive action axes với `|a|>0.99`, average |pre-tanh z| = 2.735, no nonfinite. BN counters ở cả hai hidden layer đều 79/79 trên cả 6 actors; target BN buffers == online BN buffers sau actor update.
- Không gọi đây là convergence: 160 steps chỉ smoke test, và 4 held-out episodes không đủ để suy ra năng lực học lâu dài. BN **không** chứng minh khắc phục tanh saturation; cần thực nghiệm baseline vanilla và nhiều seed/steps nếu so sánh khoa học.
- Run result: `/workspace/v255_matd3_two_hidden_bn_rooftop_s44.json`, checkpoint `/workspace/v255_matd3_two_hidden_bn_rooftop_s44.pt` (~188MiB), progress `.progress.jsonl` và stdout `.stdout.log` trên Vast. Full checkpoint không được nhúng vào source repository.

## Hợp đồng và test

- `tests/test_v255_matd3_actor_hidden_bn.py`: thứ tự layer, frozen Critics/vanilla init, target inference, BN only updates on actor delay, batch=1, outputs ±1, checkpoint save/load and format rejection, CLI rejection, GPU optimizer.
- V248 existing tests không đổi; hạn chế 500 dòng của `run_v81_real_rollout.py` giữ nguyên. V254 scenario YAML không sửa.

Tiện hơn, để chạy lại đúng hai seed với output mới, dùng:

```bash
PYTHON=/workspace/.venv-v250/bin/python bash scripts/experiments/v255_matd3_actor_hidden_bn/reproduce.sh /workspace/v255_reproduce_new
```

Script `reproduce.sh` dùng cấu hình train nhanh và xuất model-only checkpoint. Đổi output directory khi chạy lại vì runner không ghi đè log đã có.
