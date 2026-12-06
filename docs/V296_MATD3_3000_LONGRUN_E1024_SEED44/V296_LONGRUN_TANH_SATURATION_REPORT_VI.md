# V296 — Kiểm tra MATD3 tanh saturation khi tăng từ 1.000 lên 3.000 vector-step

**Ngày:** 2026-12-06. **GPU:** RTX 3060 12 GB. **Source thực thi:** `6dbc79081c62d95d44a0b9285d54a6348a7c7348` (clean, không sửa code), giữ V295 frozen. **Code tham chiếu:** `uav_network/algorithms/baselines/benchmarl_matd3_reference.py`.

## Cấu hình giữ nguyên

- 1.024 parallel env, 6 UAV, Actor local 95D, XY2, independent twin centralized critics 582D, fixed event-based comm, không BN, không safety shield, FP32 trên GPU.
- 15 targets, 10 buildings, 3 blackout, seed train 44, eval 55 ×32 episodes; cùng `scenario_sha256=5b447000ff5e52d7e1a97f24afed90824c05d796b67d35f94084507b4b8e8186`.
- Replay 500.000 FP32, batch 2.048, starts 4.096, 4 critic updates/vector-step, warmup 4.096 real transitions, γ=.99, τ=.005, delay=2, pre-tanh regularizer=.001, shared team reward.
- Khác biệt chính duy nhất về **thiết lập**: `--steps 1000` → `--steps 3000`. **Độ dài training** làm trạng thái chính sách/replay thay đổi; không phải ablation kiểm soát mọi nhiễu ngẫu nhiên qua nhiều seeds.

## Xác minh tái lập / GPU

- **Prefix exact match**: 10/10 progress records tại step 100..1000 của V296 bằng đúng 10/10 records V295 đã lưu, so sánh JSON object. Đây là evidence mạnh cho chạy nối dài cùng seed/code/config, **không phải checkpoint resume**; V296 train từ đầu.
- `status=V84_ROLLOUT_COMPLETED`, `integration_pass=True`, `steps=3000`, `updates=11988`, `true transitions=3,072,000`, `completed episodes=16,163`, `elapsed=780.564s`, GPU process exit 0.
- `scientific_status=CONVERGENCE_AND_MISSION_SUCCESS_UNPROVEN`; safety gate=False.

## Kết quả

| Chỉ số | Step 1000 | Step 2000 | Step 3000 |
|---|---:|---:|---:|
| Training-minibatch motion saturation, abs(tanh(z))>0.99 | 92.55% | 86.56% | 86.32% |
| Mean abs pre-tanh logits | 4.815 | 4.845 | 4.746 |
| Critic loss — last logged update | 8215.4 | 14733.6 | 12518.3 |

Saturation trung bình **trên 20 mốc 1100..3000**: 86.45%, dao động 82.63–89.88%. **Không có xu hướng giảm về 0.** Saturation giảm 6.22 điểm phần trăm so với mốc 1.000, nhưng ở mức 86.32% vẫn rất nghiêm trọng.

| Heldout eval seed55 / 32 episode | 1.000 step | 3.000 step | Δ |
|---|---:|---:|---:|
| Return (cao hơn tốt hơn) | -15074.27 | -16278.18 | -1203.91 |
| Coverage | 34.07% | 35.57% | +1.50 pp |
| GCS delivery | 18.33% | 20.83% | +2.50 pp |
| Episode length | 178.44 | 191.22 | +12.78 |
| Full 15 target success | 0% | 0% | 0 |

- `outside_AoI` aggregate per UAV×vector-step: 81.41% → 80.64% (cumulative over different step windows; **không phải** per-episode heldout metric). Tổng số event tăng vì thời lượng 3×.
- Tất cả 16,163 episode kết thúc với lý do `all_uavs_depleted`, không có `all_targets_confirmed_at_gcs`. Reward/return heldout xấu hơn dù coverage tăng nhẹ.

## Kết luận và giới hạn

**Thử train lâu hơn đã chạy xong, saturation giảm nhẹ ở cuối nhưng KHÔNG biến mất và không có cải thiện nhiệm vụ nhất quán.** Không nên suy luận train thêm 20K episode tự giải quyết tanh saturation. Đây mới **một seed** và actor saturation được lấy trên **minibatch train**, không phải đo trực tiếp trên tất cả heldout observations. Chưa chạy gradient ∥∇a Q∥, histogram từng agent, test reward-scale/action regularization một biến mỗi lần. Không phát hiện bug MATD3 qua thí nghiệm này; đây là vấn đề tối ưu/chất lượng chính sách còn mở.

## Tệp bằng chứng

- `v296_v295_matd3_e1024_s3000_seed44.json`, `.progress.jsonl`, `.log` — bản sao byte-for-byte từ Vast sang Sandbox, xác minh SHA256.
- `v296_saturation_timeseries.csv` — 30 mốc 100 step, full training observables.
- `v296_results_summary.json` — đối chiếu tái lập/config/eval và SHA256.

```bash
python -m scripts.gpu.run_v295_matd3_reference \
  --algorithm matd3 --output /workspace/v296_v295_matd3_e1024_s3000_seed44.json \
  --envs 1024 --steps 3000 --batch-size 2048 --learning-starts 4096 \
  --replay-capacity 500000 --updates-per-step 4 --log-interval 100 \
  --seed 44 --eval-seed 55 --eval-episodes 32 \
  --world-device cuda:0 --learner-device cuda:0 --allow-experimental-physics
```
