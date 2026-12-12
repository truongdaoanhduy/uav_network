# V294 — Kiểm toán BenchMARL, DDPG, TD3, MATD3 và kết quả GPU 1.024 × 1.000

Ngày 06/12/2026. **Mã chạy GPU:** commit `9ed8ca683a1a0e021bdbd5754020b70b29bd0ad4`, nhánh `experiment/v294-matd3-ddpg-head-init-parity-20261206`.

## A. Công trình và source code đã đọc thật

1. BenchMARL chính thức: https://github.com/facebookresearch/BenchMARL/blob/main/benchmarl/algorithms/maddpg.py — `Maddpg`, `DDPGLoss`, centralized critic, `TanhDelta` (khi `use_tanh_mapping`). **Không phải một bản MATD3 có sẵn.** Không có quy tắc cứng `z∈[-3,3]`.
2. DDPG (Lillicrap et al., 2016): https://arxiv.org/abs/1509.02971 — `[-3e-3,+3e-3]` là *uniform initialization of final-layer weights/bias*, không phải clipping pre-tanh sau train.
3. TD3 (Fujimoto et al., ICML 2018): https://github.com/sfujim/TD3/blob/master/TD3.py — 2 critics, clipped double Q, target action smoothing, delayed Actor, Polyak.
4. MATD3 (Ackermann et al., 2019): https://arxiv.org/abs/1910.01465 và code: https://github.com/JohannesAck/MATD3implementation/blob/master/matd3/matd3/trainer/matd3.py — **2 Q cho từng agent i**; actual source `p_train`: actor loss `-mean(Q1) + 0.001*mean(policy_flatparam²)`; `q_train`/`update` min target Q1/Q2, delay. V293 hiện chưa có term regularization nhỏ này. Một chi tiết impl, không phải điều kiện bắt buộc của mọi MATD3.

## B. Code V293 đã kiểm toán

- 6 local Actors, mỗi Actor `Linear(95,256)→BN→ReLU→Linear(256,256)→BN→ReLU→Linear(256,5)`. 2 XY logits sau tanh, 3 logits communication học bằng masked straight-through Gumbel. **Không phải MATD3 continuous thuần.**
- 6×Q1 và 6×Q2 online, 6×Q1 và 6×Q2 target, 6 target actors; 12 independent online critics cho 6 UAV (không phải 2 cho toàn đội).
- Critic target: `r+gamma*(1-terminal)*min(Q1',Q2')`, target XY smoothing σ=.2, noise clip=.5 và action clamp[-1,1], gamma=.99, τ=.005, Actor + Polyak delay=2; 3-class target network action argmax có mask. Regular actor loss V293: `-mean(Q1)`; khác author code small actor reg=0.001.
- V293 dùng **shared team scalar reward** cho tất cả 6 Q_i, trong khi MATD3 paper dùng per-agent `r_i`. V293 có network learned comm (khác author MATD3 MPE). BatchNorm target running stats được copy sau actor update, không bị update từ eval.
- Đã xác minh `ZhangV289HiddenBNMATD3.update`: **chỉ có 1 lần `super().update(batch)` mỗi caller update**, không có bug double-update đã nghi ngờ lúc đầu.

## C. V294 ablation: chỉ *final-layer initialization*

- V293 code/checkpoints/scene giữ nguyên; V294 class riêng, checkpoint_format khác.
- Actor XY rows 0:2 của final Linear weight+bias, và final layer của Q1/Q2 (12 critics), khởi tạo `Uniform(-.003,.003)`; Actor comm logits 2:5 vẫn y hệt V293 (same seed). Targets hard-sync, BN buffers copied.
- **Không đặt hard clamp lên pre-tanh, không thay action, reward, network MAC/PHY, FOV, GCS, scene (15 target, 10 buildings, 3 blackouts), pin, policy delay hay hyperparams.**
- V294 extra RNG draws khi reinitializing heads nên same seed **không đồng nghĩa common random numbers** ở tất cả các noise batches. Chỉ một seed, cần multi-seed.

### Kết quả trước training: 128 scene V293 reset, CPU seed44

| Metric | V293 | V294 |
|---|---:|---:|
| Mean absolute pre-tanh logit | 0.05614 | 0.00345 |
| Max absolute pre-tanh logit | 0.16015 | 0.00783 |
| Fraction |tanh(z)|>0.99 | 0% | 0% |

V293 **không bị tanh saturation ở initialization**. Cả hai có saturation sau training.

### GPU 1.024 env × 100 vector steps, 388 updates, seed44, 8 eval episode

| Metric | V293 | V294 |
|---|---:|---:|
| Tanh saturation % cuối | 91.57 | **48.89** |
| Mean absolute pre-tanh z cuối | 3.687 | 2.653 |
| Heldout return | -18220.92 | -19799.25 |
| Coverage % | 17.25 | 16.75 |
| GCS delivery % | 0.00 | 0.00 |
| OOB scheduled UAV-step % | 73.60 | 71.41 |

### GPU 1.024 env × 1.000 vector steps, 3.988 updates, seed44, 32 eval episode

| Metric | V293 | V294 |
|---|---:|---:|
| Tanh saturation % cuối | 94.48 | **85.73** |
| Mean absolute pre-tanh z cuối | 6.241 | 5.056 |
| Heldout return | **-16155.11** | -17035.02 |
| Coverage % | 25.79 | **27.65** |
| GCS delivery % | **11.04** | 6.04 |
| Full15 success % | 0.00 | 0.00 |
| Outside AoI scheduled UAV-step % | **86.91** | 88.75 |
| Building occupancy scheduled UAV-step % | 0.766 | **0.560** |
| Pair-violation units per UAV-step | 0.1095 | **0.0480** |
| Avg eval episode length | 176.47 | 193.12 |

**Verdict:** Initialization helps early tanh saturation and partly late saturation, but fails to improve all mission metrics: GCS delivery decreases by ~5 percentage points and outside AoI increases by ~1.84 points. Remaining 85.73% saturation at end, no full15 success. Claiming 'fix' would be false. Need separate actor regularization, reward/credit and boundary tests before high-budget training.

## D. Reproducibility/links

- Raw GPU JSON `v294_gpu_e1024s100.json`, `v294_gpu_e1024s1000.json` and their log, progress: RTX3060, FP32, 1.024 envs, U=4, batch=2048, replay=500000, training seed44, heldout seed55; `V293` same setup.
- A/B JSON `v294_vs_v293_e1024s100_verified.json` and `v294_vs_v293_e1024s1000_verified.json` are generated by `scripts/gpu/compare_v294_with_v293.py`. Comparator refuses mismatched scene, seed, number of updates, learner parameters and actor schema.
- Raw 1000 GPU JSON SHA256 `2a4011fb0b09bf5ffb35dc7e2699717b3202f519defc42ec3a946090d0b0de40`; `v294_gpu_sha_manifest.json` separately records each original file SHA; tarball `v294_proof_gpu_1000_steps.tar.gz` includes raw logs and results.
- Tests focus `tests/test_v294_matd3_benchmarl_ddpg_head.py`, CPU–GPU targeted tests and prior version regression; same-agent skeptical 100x SELF-REVIEW (not independent reviewer).
- Unrelated `docs/V283_FULLFLOW_MATD3_EVIDENCE/` intentionally untouched; historical V293/MATD3 source branch preserved.
