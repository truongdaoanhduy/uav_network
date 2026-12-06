# V295 — Đối chiếu BenchMARL MADDPG, paper MATD3 và kết quả thực nghiệm GPU

**Ngày:** 06/12/2026. **Mã thực sự chạy GPU:** `6dbc79081c62d95d44a0b9285d54a6348a7c7348`. Môi trường: RTX 3060 (FP32), 1.024 env, 6 UAV, 15 targets, 10 buildings, 3 blackout zones, h=50 m, v_max=50 m/s, a_max=10 m/s², FOV 50 m, 1.000 vector-step, seed44, 3.988 updates, 32 heldout episode eval seed55.

## Step 1 — Source gốc đã đọc

- BenchMARL Meta chính thức: https://github.com/facebookresearch/BenchMARL/blob/main/benchmarl/algorithms/maddpg.py — **chỉ MADDPG** `DDPGLoss`, `TanhDelta`, centralized Q; không có class MATD3 trong `benchmarl/algorithms/__init__.py`.
- MADDPG Lowe et al. NeurIPS 2017, Eq (5),(6): https://proceedings.neurips.cc/paper/2017/hash/68a9750337a418a86fe06c1991a1d64c-Abstract.html và https://github.com/openai/maddpg/blob/master/maddpg/trainer/maddpg.py.
- MATD3 Ackermann et al. 2019 Eq (5), Algorithm 1: https://arxiv.org/pdf/1910.01465 và official code https://github.com/JohannesAck/MATD3implementation/blob/master/matd3/matd3/trainer/matd3.py.
- TD3 Fujimoto ICML 2018: https://github.com/sfujim/TD3/blob/master/TD3.py, and initial uniform random actions in https://github.com/sfujim/TD3/blob/master/main.py.

## Step 2 — Findings and code implementation

- V293 **already had** per-UAV twin Q, `min(Q1,Q2)`, target-policy smoothing and delayed Actor. No verified double-update bug or hard pre-tanh clamp. These are proper TD3 mechanisms; `tanh` saturation alone is not proof of incorrect algorithm code.
- **Distinctions:** V293 Actor trains 5 logits XY2 + masked Gumbel comm3, uses hidden BatchNorm and shared team reward. Not bit-for-bit from BenchMARL MADDPG or Ackermann MATD3 source. Actor gradient still holds other agents replay actions fixed.
- New `BenchMARLMATD3Reference` class implements an isolated **continuous XY2 MATD3**, 6 local Actor 95→256→256→2, no BN, 6×(Q1+Q2) independent 582D centralized critics, target Q1/Q2 + target actors. V293 environment/world stays unchanged. Comm is **fixed local event rule**, not learned; no shield.
- Replay in paper is `r_i` for each agent; **current world only provides one shared reward r**. Core V295 accepts `[B,6]` per-agent, tested with exact arithmetic, but current GPU V295 explicitly trains team reward replicated to six critics. This is valid cooperative specialization, **not exact paper per-agent reward replication**.
- Critic: `y_i=r_i+gamma*(1-term_i)*min(Q1'_i(x',a'),Q2'_i(x',a'))`; target policy adds clipped Gaussian noise to all 6 XY actions (σ=.2, clip=.5); Actor delayed every 2, Q1 only; Polyak τ=.005, γ=.99. Optional source-derived `1e-3 mean(z_i²)` regularization (enabled here), unclipped z before tanh.
- Paper experiment hyperparameters/architecture (64/64 or 400/300) differ from this UAV baseline (256/256, Adam3e-4, batch2048): algorithm-equation alignment **does not assert paper's original experiment reproduction**.

## Step 3 — Numerical tests

- CPU: 12 focused tests PASS including independent scalar math oracle for min-Q and terminal, different per-agent Bellman rewards, Q1 actor-only gradient (online Q2 mutated), actor every two Q updates, zero-oracle comm, file checkpoint format separation, real CPU world+evaluation.
- CPU targeted+prior regression final: 65 PASS, 19 skipped CUDA tests.
- Vast GPU integration regression: **17 PASS** on the pinned source commit; 1.024×100 and 1.024×1.000 flow both PASS.
- At 128 fresh scenes before any training, pre-tanh `mean|z| = 0.05177`, `max|z| = 0.13422`, tanh saturation **0%**. This confirms saturation emerges during optimization, not initial large logits.

## Step 4 — Real GPU runs

### 1.024 env × 100 steps (388 updates, 8 eval episode)

| Metric | V293 hybrid | V295 reference |
|---|---:|---:|
| Final tanh saturation (%) | 91.57 | 93.92 |
| Mean abs pre-tanh z | 3.69 | 3.34 |
| Heldout return | -18,220.92 | -22,671.15 |
| Coverage (%) | 17.25 | 12.31 |
| GCS delivery (%) | 0.00 | 5.00 |
| OOB UAV-step (%) | 73.60 | 82.95 |

### 1.024 env × 1.000 steps (3.988 updates, 32 eval episode)

| Metric | V293 hybrid | V295 reference |
|---|---:|---:|
| Final tanh saturation (%) | 94.48 | **92.55** |
| Mean abs pre-tanh z | 6.24 | 4.82 |
| Heldout return | -16,155.11 | **-15,074.27** |
| Coverage (%) | 25.79 | **34.07** |
| GCS delivery (%) | 11.04 | **18.33** |
| Full15 success rate (%) | 0.00 | 0.00 |
| OOB scheduled UAV-step (%) | 86.91 | **81.41** |
| Building occupancy count | 47,082 | 66,910 |
| Pair violation units count | 673,062 | 282,876 |
| Evaluation mean episode length | 176.47 | 178.44 |
| Train episodes ended due to battery | 5,120/5,120 | 5,120/5,120 |

**Verdict:** MATD3 mathematical code aligns with cited Alg 1 and data flow and passes targeted tests. But **tanh saturation 92.55%**, OOB 81.41%, no full 15-target success. This is a scientific/performance failure, not evidence a missing twin-Q or delayed update. Compare V293 vs V295 is **multi-factor**; measured improvement in coverage/GCS/return is not causally isolated to MATD3 architecture. Conversely, V295 building occupancy is *worse* (66,910 vs 47,082), so no claim of safer trajectories.

## Step 5 — Reproducibility and source SHA

- GPU source commit: `6dbc79081c62d95d44a0b9285d54a6348a7c7348`.
- GPU JSON SHA256 `v295_gpu_e1024s1000.json`: `8cd99a63ca2fcdfa3674f664dea502703cef410c13e63850292ce54c07a5958c`.
- Bundle `v295_proof_gpu_1000_steps.tar.gz` contains GPU JSONs, logs, progress and regression log, manifest with individual SHA256; Sandbox extraction verified all 6 files.
- CPU debug `v295_pretraining_cpu128_initial_logits.json`, source script `scripts/gpu/probe_v295_matd3_initial_logits.py`.
- Re-run comparison using `scripts/gpu/compare_v295_reference_to_v293.py`, which checks identical scene, seed, hyperparameters, reward engine, eval seed and update count while explicitly recording changed action scheme / BN / warmup / regularization.
- Original frozen V293/V294 and unrelated untracked `docs/V283_FULLFLOW_MATD3_EVIDENCE/` were intentionally not changed.
