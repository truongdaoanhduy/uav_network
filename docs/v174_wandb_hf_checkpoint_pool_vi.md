# V174 — Theo dõi baseline MASAC/MATD3 nguyên bản & đánh giá checkpoint theo slot Warp

**Ngày:** 30/11/2026. **Nhánh:** `experiment/v174-metrics-resource-evalpool-20261130`.
**Kịch bản vẫn V157/H1000**, 6 UAV, 1 km², 15 target, belief DS 20×20, XY2 actions, TX 0,1 W, PEER dissemination OFF. Không sửa các file learner MATD3/MASAC canonical, reward, YAML, MAC/PHY, safety shield.

## 1. W&B online sẽ vẽ gì?

W&B dùng hai tầng: **Training + validation/test** từ `v151_tracking.py` (không sửa file cũ), và **Resource** từ `v174_tracking.py`.

| Category | W&B scalar | Ý nghĩa / chiều tốt |
|---|---|---|
| Mission | `validation/full15_success/mean` | % episode thành công đầy đủ 15 mục tiêu tại GCS, CÀNG CAO CÀNG TỐT |
| Mission | `validation/gcs_delivery_pct/mean` | % mục tiêu phát hiện đúng được giao về GCS, càng cao càng tốt |
| Mission | `validation/gcs_delivered_coverage_pct/mean` | % cell map có dữ liệu thật đã được GCS nhận; khác mẫu số delivery mục tiêu |
| Mission | `validation/team_coverage_pct/mean`, `validation/team_coverage_legal_pct/mean` | Độ phủ không gian, tăng là tốt khi giữ các tiêu chí khác |
| Mission | `validation/false_confirmed_cells/mean` | False confirmation, CÀNG THẤP CÀNG TỐT |
| Safety | `validation/safety_failed/mean`; `safety/shield_intervention_mean`; `safety/*` | Tỷ lệ unsafe & can thiệp shield, càng thấp càng tốt |
| Reward | `validation/return/mean`, `validation/return/iqm`, `validation/return/std` | Chỉ đánh giá sau khi kiểm tra mission/delivery/false positives/safety |
| Efficiency | `validation/battery_pct/mean`, `validation/length/mean` | Tài nguyên còn lại, thời gian hoàn thành (bối cảnh nhiệm vụ cần rõ) |
| Stability | `optimizer/critic_loss`, `optimizer/actor_loss`, `optimizer/alpha_mean` | Chẩn đoán divergence, actor collapse; không phải chỉ số mục tiêu |
| Train | `train/*`, `reward_trace/*`, `termination/*`, `optimizer/learning_rate` | Learning curves/training-vs-validation gap; trục x là true transitions |
| GPU | `resources/gpu_0/vram_used_mib`, `resources/gpu_0/vram_peak_observed_mib`, `resources/gpu_0/utilization_pct` | GPU 0; tương tự cho **mọi GPU nhìn thấy được** qua nvidia-smi |
| CPU/RAM | `resources/process/rss_mib`, `resources/process/peak_rss_mib`, `resources/process/cpu_pct_one_core_100` | Tiến trình Python trainer, 100%=một core CPU |
| Node | `resources/host/ram_used_mib`, `resources/host/ram_peak_observed_mib`, `resources/host/cpu_util_pct` | Tài nguyên TOÀN node, không phải chỉ tiến trình |
| Checkpoints | `checkpoint/index`, `checkpoint/return/iqm`, `checkpoint/delivery_pct/mean`, `checkpoint/full15_success_rate/mean`, `checkpoint/safety_failure_rate/mean`, ... | Qua bộ xuất `v174_pool_export.py`; **UNPAIRED** không dùng để chọn best |
| Test resource | `eval_resources/elapsed_sec`, `eval_resources/gpu_0/vram_used_mib`, `eval_resources/process_peak_rss_mib`, ... | Chỉ khi đã xuất kết quả pool bằng exporter |

Nguồn chuẩn thống kê RL: Agarwal et al., NeurIPS 2021, rliable (https://github.com/google-research/rliable). Nên công bố **IQM + 95% bootstrap CI trên nhiều training seeds**, tỷ lệ thành công, delivery, false confirmations và safety; không chứng minh chỉ bằng một seed/return trung bình.

**Các metrics chưa có đường đo đủ chính xác:** packet delivery ratio (PDR cần generated/sent đúng định nghĩa), end-to-end delay/AoI distribution, hop-count, queue occupancy theo từng episode, energy per delivered target, time-to-90%-delivery, AUC của held-out return. Không được tạo đồ thị với số giả hoặc suy PDR từ target delivery. Nên triển khai instrumentation trước khi dùng các chỉ số này làm luận cứ khoa học.

## 2. Resource sampling

`v174_resource_sampler.py` lấy mẫu mặc định mỗi 2 giây, báo VRAM **tất cả GPU hiện diện** (GPU-wide NVIDIA memory bao gồm Warp, PyTorch, CUDA context, các process khác), CPU% tiến trình `/proc/PID`, RSS và VmHWM peak của PID, CPU/RAM toàn máy. Hệ thống lưu `result.resources.jsonl` và `result.resource_summary.json`; W&B/Hub có nguồn raw để tái lập.

**Cảnh báo:** VRAM peak có chữ `observed`: cực đại ở các lần lấy mẫu, không phải đo max tức thời của GPU. CPU process 236% nghĩa khoảng 2,36 core tích lũy, còn host CPU% là tổng toàn bộ core. `torch.cuda.max_memory_allocated` là số riêng PyTorch, không bao gồm toàn bộ Warp GPU buffers.

Đã thử **MATD3 2 checkpoint, E4096×H1000**: 200/200 episode, max device VRAM quan sát **2.803 MiB**, Python process peak **861,4 MiB**, host RAM max quan sát **58.799 MiB**, process CPU peak **236,4% (100% = một core)**, host CPU peak **9,51%**, 57 mẫu mỗi 1 giây; 0 lỗi query GPU. Số này chỉ thuộc run cụ thể, không phải RAM/VRAM của main E1024 training.

## 3. Hugging Face: những gì lưu?

Repo dataset được định tuyến đến `duy95/uav-search-diagnostics` và có thể tồn tại độc lập với W&B. Có 6 streams: `progress`, `validation`, `optimizer`, `reward`, `test`, **`resources`**, mỗi stream chia immutable ZIP shards (chứa JSONL + SHA256). Khi `HF_TOKEN` tồn tại, mirror upload lên dataset cùng run-id, seed, scenario hash. Các model được tải lên **theo sự kiện validation snapshot** (SHA trước khi upload) và `best`/`final` sau khi kết thúc. Đối với checkpoint pool, exporter tạo `checkpoint_pool.json`, `checkpoint_metrics.jsonl`, `summary.json`, `resources.jsonl` và `resource_summary.json` trong ZIP.

Nếu **Vast không có HF_TOKEN**, chỉ tạo local ZIP; **không** khẳng định đã upload online. Nếu **Vast không có WANDB_API_KEY**, W&B tạo offline run chờ `wandb sync`. Trong lần kiểm tra này hai token không hiện diện; **offline W&B PASS và sáu HF ZIP shards cục bộ PASS**, cloud upload **NOT TESTED**.

Không upload token, `.env`, full-state replay checkpoint mặc định. Model-only `.pt` không đủ khôi phục hoàn chỉnh optimizer/replay/Warp/RNG. Full-state P02 yêu cầu dư dung lượng, tối thiểu ~32,8 GiB trống và đang bị chặn trên node Vast dung lượng thấp.

## 4. Snapshot/model selection & test

- `v174_observability_launch.py` mặc định **validation check mỗi 100 completed training episodes**; `--keep-validation-snapshots 0` tự chọn tối đa 41 (đối với 2.000 target/100 thì giữ tối đa 20). Mỗi validation event save model-only `.pt` trong `model.eval_snapshots/stepXXXXXXXX.pt`; độc lập `best.pt`, `final.pt`. Chỉ tối đa **N retained**, không bảo đảm có N snapshots: nhiều env kết thúc cùng một vector step có thể nhảy qua nhiều ngưỡng episode, runner chỉ trigger một lần. Không đánh đồng "một snapshot/100 env" với "một snapshot/100 training episodes".
- Best hiện chọn **lexicographic** theo full15_success, GCS_delivery, team_coverage, return. False confirmations/safety cần báo cáo như gate riêng, không ngầm tự thay thuật toán.
- Sau khi training, **final held-out test chỉ chạy trên best validation checkpoint**, tập seed mới (`train_seed+200000`), tối đa **4096 episodes** qua `--eval-episodes 4096`. Không dùng test để chọn best. Validation mặc định 100 episode, seed (`train_seed+100000`).
- `v174_checkpoint_pool_eval.py`: một Warp world E4096 được gán disjoint, CP1 env 1..100, CP2 101..200, ..., CP41 4001..4096 (96 env cuối); nếu chỉ có 20 checkpoints thì 2000 được chấm, 2096 idle vẫn được mô phỏng. Quá 41 checkpoint tự chia wave tiếp theo.
- **Cách này không paired giữa checkpoint** vì env index khác nhau tạo random world khác nhau. Pool là throughput/diagnostic, **cấm dùng để xếp best**. Nếu muốn so sánh khoa học CP1/CP2, phải dùng cùng các seed/map qua `evaluate_policy_heldout` trên mỗi checkpoint (và multi train-seed), hoặc triển khai cloned-world paired benchmark. `--split test` của pool vẫn cho phép để kiểm tra kỹ thuật, nhưng không dùng các test groups để lựa chọn model.

## 5. Lệnh đã có (chạy tùy ý; main training **chưa** chạy)

```bash
# Kế hoạch thuần canonical: không tiêu GPU vì thiếu --execute
python scripts/gpu/v174_observability_launch.py \
  --algorithm both --episodes 2000 --steps 1000 --seed 44 \
  --validation-every-episodes 100 --validation-episodes 100 \
  --eval-episodes 4096 --offline-ok

# Huấn luyện thật sau khi quyết định disk/token và chi phí GPU: thêm --execute.
# Model-only snapshots/validation independent full-state resume.

# Xem trước phân chia CP theo nhóm env, không chạy GPU
python scripts/gpu/v174_checkpoint_pool_eval.py \
  --algorithm matd3 --capacity 4096 --group-size 100 \
  --split validation --checkpoint-glob 'outputs/.../model.eval_snapshots/step*.pt' \
  --output outputs/v174_checkpoint_pool_validation.json --dry-run

# Đánh giá nhóm CP thật sau training: bỏ --dry-run (E4096/H1000)
# Nếu cần test theo đúng pool, đổi --split validation thành --split test và output riêng.

# Sau khi pool hoàn tất: lưu W&B plot + ZIP shard HF
python scripts/gpu/v174_pool_export.py \
  --input outputs/v174_checkpoint_pool_validation.json --offline-ok
```

### Kiểm chứng thật

- 17/17 V174 targeted tests PASS, gồm boundaries 4096, overlap, dtype, actor-only deterministic parity MASAC/MATD3 với canonical, HF snapshot SHA/dedupe, W&B resource mapping.
- E4096×H1000 validation MATD3: 200/200 episode và 56,87 s; E4096×H1000 test trên seed khác: 200/200 episode, 57,37 s, peak CPU/GPU ghi trên.
- `v174_tracking.py` offline W&B có resource charts; mirror tạo đủ 6 streams ZIP shard trong kiểm thử.
- Không có 2.000-episode official pilot, không claim convergence hay reward improvement.
