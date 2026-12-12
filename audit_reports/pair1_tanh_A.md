# Forensic Audit Report — Agent 1A: MATD3 Tanh Saturation, 47 V398 Method Trials, and Online Convergence / GPU Repeatability

- **Target Workspace**: `/working_dir/c_1576c711e877ab7e/work_v398/`
- **Date**: 2026-12-12
- **Scope**: Primary-source audit of V398/V397 reports, `EXPERIMENTS_V398.csv` (47 completed learner runs), `GPU_ONLINE_REPEATABILITY_V398.json`, `audit/v398_method_trials/{methods.py,run_one.py,run_online.py}`, and `baselines_clean/{matd3_benchmarl_fp32.py,fast_matd3_simbav2_fp32.py,masac_benchmarl_fp32.py,flash_masac_dist_fp32.py,zero_drift_adam_fp32.py,normalization_fp32.py,unified_e2e_train_eval_2xt4.py}` plus reward/observation kernels.

---

## 1. True Root Cause of MATD3 Tanh Saturation in V398

Tanh saturation in V398 is **not** caused by corrupt/NaN data, nor by a single isolated bug. Verified replay data (`REAL_REPLAY_INPUT_AUDIT.json:6-29`, SHA256 `7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d`) is strictly finite (`0` NaN/Inf, `504/504` exact transition continuity, `0` route mask violations, `0` XY norm violations beyond FP32 tolerance `1.000000119`). Instead, saturation arises from a **three-layer compounding mechanism** where Layer (c) is the **necessary and sufficient primary driver**, while Layers (a) and (b) act as **accelerators and directional amplifiers**.

### 1(a). Input / Output Scaling (Accelerators, Not Sole Cause)

1. **`compact90` Observation DC Bias**:
   - Defined in `scripts/gpu/compact_actor_obs_v370.py:16-20` (slices 95D obs to 90D by dropping 5 per-peer derived distances).
   - Verified in `audit/v397_followup/evidence/REAL_REPLAY_INPUT_AUDIT.json:6-29` and `docs/v398_method_trials/CLAIM_CHECK_V398_VI.md:7`: raw `obs` shape `(64, 8, 6, 90)` has range `[-1.8133808, +1.6839590]`, global mean **`+0.5268456`**, std **`0.5331273`**, and **24 constant `+1.0` channels** (indices `9, 26–46, 77, 82`, representing alive/padding/validity flags).
   - **Causal isolation**: Centering alone (`canonical_center`) reduces 1k-update CPU `sat99` from `85.60384%` to `71.68782%` (`-13.92 pp`) and `feature_norm_mean` from `32.14212` to `19.18455`. Full empirical normalization (`canonical_obsnorm`, `baselines_clean/normalization_fp32.py:28-148`) reduces `sat99` to `53.76790%` (`RESULT_TABLES_V398.md:11,12,23`). Thus, DC bias accelerates positive ReLU activation growth, **but removing it still leaves >53% saturation**.

2. **Reward Scale (`[-200.15, +1312.27]` in V398, NOT `[-230, +1020]`)**:
   - **Forensic correction**: The prompt cites `[-230, +1020]`, but the actual frozen V398 512-transition replay has reward range **`[-200.1466, +1312.2681]`** (mean `-19.2926`, std **`169.1846`**; `BAO_CAO_THU_TUNG_PHUONG_PHAP_V398_VI.md:37`, `BAO_CAO_NGUYEN_NHAN_V397_VI.md:56`). The 8192-transition V397 replay spans `[-250.0931, +1848.1838]` (`BAO_CAO_NGUYEN_NHAN_V397_VI.md:58`).
   - **Causal isolation**: `ReturnScaledRewardNormalizerFP32` (`baselines_clean/normalization_fp32.py:150-264`) alone (`canonical_returnnorm`) drops `sat99` from `85.60384%` to `62.77669%`, and combined with `ObsNorm` (`canonical_obs_returnnorm`) drops it to `51.57878%` (`RESULT_TABLES_V398.md:24,26`). In V397, scaling rewards by `0.01` dropped saturation from `68.8965%` to `55.2734%`. Large unscaled rewards inflate critic Q-values (`q1_policy_mean = 550.38` at 1k CPU, `12,329.63` at 10k GPU) and `||∇_a Q||`, **but rescaling alone still leaves >51% saturation**.

### 1(b). Scenario / Environment Components (Directional Pressure & Gradient Geometry)

1. **RF Energy Penalty ~1000×–10,000× Weaker Than Mission/Cognition Rewards**:
   - The active runner uses `reward_mode = "zhang_oracle_v392"` (`baselines_clean/unified_e2e_train_eval_2xt4.py:432,694-706`), which routes through `scripts/gpu/one_hop_reward_v393.py:31,54-58` (`local_weight=1.0, gcs_weight=2.0`) to `scripts/gpu/train_joint_radio_v345.py:90-109`.
   - Exact shaping formula (`scripts/gpu/train_joint_radio_v345.py:105`):
     ```python
     shaping = 2.*novel_entries + .2*peer_novel_entries - 10.*avoidable_energy - .02*tries
     ```
   - With `p_min_w=0.025 W`, `p_max_w=power_cap_w=0.1 W` (`methods.py:192`), `pa_static_w=0.5 W`, `pa_slope=5.0` (`research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:72-73`), and sub-millisecond 802.11 TX airtime per step, `avoidable_energy` per step across 6 UAVs is `O(10^-3 to 10^-2 J)`, yielding an energy penalty of only **`-0.01` to `-0.1`** per step—compared to `mission` exploration/discovery/TP/safety rewards of **`O(100–1312)`** (`mission_v79_kernels.py:448-452`, `REAL_REPLAY_INPUT_AUDIT.json`).
   - **Effect & Epistemic Caveat**: This `~10^3–10^4×` imbalance gives the critic a near-monotonic preference for higher RF transmit power (maximizing SNR/delivery at negligible energy cost). Consistent with this, RF channels saturate most severely in long runs: at 10k GPU updates, `fast_baseline` has `sat99 = [17.09%, 18.46%, 85.97%, 84.34%]` (`X, Y, RF1, RF2`) and `canonical_baseline` has `[64.58%, 66.47%, 100.0%, 98.54%]`. However, as `BAO_CAO_THU_TUNG_PHUONG_PHAP_V398_VI.md:51,63` notes, RF channels are not *always* first to saturate (at CPU update 100, `Y` and `RF1` hit 100% while `RF2` is 0%), and without a counterfactual same-state RF sweep, boundary RF actions (`+1.0`) may be task-optimal under the current reward rather than a scenario bug.

2. **XY Unit-Disk Projection Dead-Zone (Radial Collapse, Tangential Preserved)**:
   - In `baselines_clean/matd3_benchmarl_fp32.py:163-171`:
     ```python
     norm = torch.sqrt((xy2 * xy2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
     xy2 = xy2 / norm.clamp_min(1.0)
     ```
   - Whenever `||tanh(z_xy)||_2 > 1` (the `1 - π/4 ≈ 21.46%` corner region of `[-1, 1]^2`), the projection `a_xy / ||a_xy||_2` has Jacobian `(I - n n^T) / ||a_xy||_2`: **the radial gradient is identically zero** (creating a radial dead-zone where critic gradients cannot pull `||a_xy||` back inside the disk), while the **tangential (directional) gradient is preserved** (`CLAIM_CHECK_V398_VI.md:43-45`).
   - By contrast, `FlashMASACDistFP32` (`baselines_clean/flash_masac_dist_fp32.py:89-121, 548-555`) sets `project_xy=False` and uses bijective `radial_tanh_xy` with exact `log|det J(u)|`, avoiding corner-clipping distortion.

### 1(c). Model, Algorithm, and Optimizer (Primary Root Cause)

The **proximate, causally proven root cause** is that **unbounded actor pre-activation logits `z` receive persistent outward critic gradients `∂(-Q)/∂z = ∂(-Q)/∂a · (1 - tanh²(z))` with zero opposing restoring force**, amplified by **unconstrained trunk/head norm growth** and **Adam's approximate gradient-scale invariance**:

1. **Direct Gradient & Frozen-Critic Proof**:
   - In V397 (`CPU_CAUSAL_BASELINE_GRADIENT_1000.json`, `BAO_CAO_NGUYEN_NHAN_V397_VI.md:83-94`), on the real actor backward pass at update 1000, **`62.1745%`** of active continuous components (`67.9004%` among `|g| > 1e-10`) had critic gradients pushing `z` **away from 0**.
   - **Crucial falsification**: Freezing a random critic (`critic_lr = 0`) still produced **`61.7025%` saturation** after 1000 updates (`BAO_CAO_NGUYEN_NHAN_V397_VI.md:45,137`). Thus, neither critic overestimation nor large learned Q-values are necessary conditions for saturation—any consistent sign in `∂Q/∂a` suffices.
   - **Why MATD3 saturates whereas MASAC/FlashMASAC resist it**: `CanonicalMATD3FP32` (`matd3_benchmarl_fp32.py:782,808-818`) minimizes `-Q1(s, π(s))` with default `pre_tanh_l2_weight = 0.0` (`line 455`)—there is **zero inward restoring force** on `z`. By contrast, `CanonicalMASACFP32` (`masac_benchmarl_fp32.py:449-450, 614-616`) and `FlashMASACDistFP32` (`flash_masac_dist_fp32.py:750-751, 951-953`) include `α_c · log π_c`, whose tanh change-of-variables Jacobian `log_det = 2(ln 2 - u - softplus(-2u))` contributes an explicit inward descent force `-2 α_c tanh(u)` pulling pre-squash logits back from `±∞` (`CLAIM_CHECK_V398_VI.md:59-61`).

2. **`CanonicalMATD3FP32` Architecture + `ZeroDriftMaskedAdamFP32`**:
   - `_SharedMLP` (`matd3_benchmarl_fp32.py:224-239`) is a plain `Linear -> ReLU -> Linear -> ReLU -> Linear` trunk with **no normalization** (`actor_feature_norm=False` by default, `line 456`).
   - `ZeroDriftMaskedAdamFP32` (`baselines_clean/zero_drift_adam_fp32.py:63`) updates `p ← p - lr · m̂ / (√v̂ + ε)`. Even as `sech²(z) = 1 - tanh²(z)` shrinks toward `1e-4`, Adam normalizes by `√v̂`, keeping parameter step sizes `O(lr)` as long as `|g| >> ε = 1e-8` (raising `ε` to `1e-4` / `1e-3` only reduces `sat99` to `74.39%` / `64.51%`).
   - Result: In `canonical_baseline`, penultimate `feature_norm_mean` explodes from `~2.27` to **`32.14212`** (1k CPU) and **`41.93221`** (10k GPU), driving `raw_abs_max` to **`16.94034`** (1k CPU) and **`60.59900`** (10k GPU), killing **`27.41%`** (1k CPU) and **`63.71%`** (10k GPU) of mapping Jacobian rows below `1e-6`.
   - Shared continuous/discrete trunk (`matd3_benchmarl_fp32.py:283-316`) contributes modestly via shared-feature norm growth, but splitting trunks (`canonical_split`, `methods.py:80-90`) still leaves **`73.25847%` `sat99`**.

3. **`FastMATD3SimbaV2FP32` Unnormalized `head` Weight + Bias Drift**:
   - `SimbaV2Actor` (`fast_matd3_simbav2_fp32.py:253-322`) uses `HyperEmbedder` (`line 188`) and `HyperLERPBlock` (`line 231`), both ending in `l2normalize(·)`, plus post-step `normalize_active_hyperdense_weights_` (`line 991`), which strictly locks `feature_norm_mean = 1.00000` forever.
   - **The structural loophole**: `SimbaV2Actor.head` (`line 293`: `nn.Linear(hidden_dim, out_dim)`) is a standard **unnormalized** `nn.Linear` with bias (unlike official FastTD3's HyperDense predictor, `CLAIM_CHECK_V398_VI.md:67`), and `SimbaV2Actor.normalize_parameters()` (`lines 299-302`) normalizes only `embedder` and `blocks`, **leaving `head.weight` and `head.bias` completely unconstrained**.
   - Additionally, C51 support `[-10, 10]` (`fast_matd3_simbav2_fp32.py:385-386`) bounds `E[Q]` but does **not** bound `||∇_a Q||` (`CLAIM_CHECK_V398_VI.md:33-35`).
   - Result: While `fast_baseline` hides saturation at 1k updates (`sat99 = 0%`, `head_norm = 5.04601`, `raw_abs_max = 2.39632`), by 10k CUDA updates `head.weight` drifts to Frobenius norm **`15.31912`** (`max(||w_k||_2 + |b_k|) = 9.53197`, `raw_abs_max = 8.04749`), causing **`sat99 = 51.46484%`** (`sat95 = 65.61687%`) even though `feature_norm_mean = 1.00000`!

---

## 2. Forensic Synthesis of All 47 V398 Method Trials (+ V397 Context)

V398 completed **47 learner runs** (`EXPERIMENTS_V398.csv`, 34 CPU fixed-replay 1k + 6 CUDA fixed-replay 10k + 4 CPU online 1k + 3 CUDA online 1k; seed 44, batch 128, strict FP32).

### 2(a). Fixed Replay — Canonical MATD3 (25 CPU 1k runs + 2 CUDA 10k runs)

| Method (`methods.py:290-315`) | Device / Updates (Actor) | `sat99` (%) | `sat95` (%) | `raw_abs_max` | `feat_norm` | `jac < 1e-6` (%) | Diagnosis |
|---|---|---:|---:|---:|---:|---:|---|
| `canonical_baseline` | CPU 1k (500) | 85.60384 | 87.46745 | 16.94034 | 32.14212 | 27.40885 | Severe trunk + logit blowup |
| `canonical_baseline` | GPU 10k (5000) | 82.39746 | 85.28646 | 60.59900 | 41.93221 | 63.71257 | Catastrophic gradient death |
| `canonical_l2_001` (`λ=1e-3`) | CPU 1k (500) | 70.70312 | 77.79134 | 11.73144 | 28.47152 | 8.46354 | Penalty too weak vs `∇Q` |
| `canonical_deadzone_001` (`0.01`, `\|z\|>2`) | CPU 1k (500) | 70.41016 | 77.52278 | 10.46574 | 27.43221 | 4.81771 | Penalty too weak vs `∇Q` |
| `canonical_center` | CPU 1k (500) | 71.68782 | 82.70671 | 23.73393 | 19.18455 | 20.84147 | DC bias not sole cause |
| `canonical_obsnorm` | CPU 1k (500) | 53.76790 | 64.07063 | 22.70383 | 21.74902 | 16.52832 | Helps, trunk still grows |
| `canonical_returnnorm` | CPU 1k (500) | 62.77669 | 71.85059 | 8.31105 | 27.41007 | 0.57780 | Helps, still saturates |
| `canonical_obs_returnnorm` | CPU 1k (500) | 51.57878 | 67.12239 | 15.78963 | 18.93785 | 6.69759 | Input+reward norm insufficient |
| `canonical_layernorm` | CPU 1k (500) | 27.02637 | 46.85059 | 6.54537 | 12.59922 | 0.00000 | Strongest single trunk fix; affine/head uncapped |
| `canonical_silu` / `canonical_elu` | CPU 1k (500) | 57.65788 / 70.69499 | 70.14 / 82.57 | 14.48 / 17.26 | 34.72 / 23.97 | 9.64 / 18.35 | Activation swap alone insufficient |
| `canonical_ln_silu` | CPU 1k (500) | 24.64193 | 43.80697 | 6.10639 | 11.16360 | 0.00000 | Improves over LN, still saturates |
| `canonical_small_head` (`U[-3e-3,3e-3]`) | CPU 1k (500) | 60.71777 | 71.67155 | 16.96592 | 51.87117 | 27.43327 | Trunk compensates (`peak=100%`) |
| `canonical_warmup200` / `warmup500` | CPU 1k (400 / 250) | 61.51530 / 60.69336 | 68.90 / 68.51 | 9.99 / 7.62 | 27.93 / 24.54 | 25.64 / 0.01 | Delays saturation only via fewer actor steps |
| `canonical_lr1e4` | CPU 1k (500) | 44.14062 | 59.38314 | 8.63147 | 24.83783 | 11.65365 | Slower drift, still saturates |
| `canonical_eps1e4` / `eps1e3` | CPU 1k (500) | 74.38965 / 64.51009 | 83.87 / 69.94 | 10.55 / 9.40 | 29.73 / 25.42 | 25.03 / 24.98 | Refutes Adam `eps` silver bullet |
| `canonical_split` | CPU 1k (500) | 73.25847 | 77.26237 | 12.06383 | 14.92865 | 5.01302 | Decoupling route head insufficient |
| `canonical_radial` | CPU 1k (500) | 52.40071 | 58.12988 | 13.38174 | 30.73831 | 32.22656 | RF still tanh; radial `sech²(r)→0` |
| `canonical_fix_c` | CPU 1k (480) | 47.00521 | 61.34440 | 7.09826 | 14.24392 | 0.00000 | Bundle still misses hard logit bound |
| `canonical_tier1` | CPU 1k (400) | 2.37630 | 23.53516 | 3.17344 | 11.16148 | 0.00000 | Best Canonical non-mapping bundle; still >0% |
| `canonical_soft25` (`tanh(2.5 tanh(z/2.5))`) | CPU 1k (500) | **0.00000** | 65.24251 | **15.92045** | 29.47375 | 2.02637 | **Illusory 0%**: `tanh(2.5)=0.9866<0.99` hides `z=15.92`; inner `sech²(z/c)→0` |
| `canonical_soft30` (`c=3.0`) | CPU 1k (500) | 54.28874 | 69.73470 | 16.47224 | 29.21451 | 0.13021 | Proves nested tanh does not stop drift |
| `canonical_ig` (surrogate clamp) | CPU 1k (500) | 40.09603* | 56.46973* | 1.18806 | 24.07463 | 28.62142 | *Near-boundary clamp (not tanh); surrogate evaluated on clipped `a` |
| `canonical_sop` | CPU 1k (500) | **0.00000** | 4.16667 | 3.28013 | 22.08186 | 0.00000 | Normalizes `mean(\|z\|)`, not `max(\|z\|)` |
| `canonical_sop` | GPU 10k (5000) | **0.03255** (peak **0.92773**) | 2.98665 | 6.25122 | 23.49992 | 0.00000 | **Saturation re-emerges** on single axes (`(100,0,0,0)→(4,0,0,0)`); has null-space `Jz=0` |

### 2(b). Fixed Replay — FastMATD3SimbaV2 (9 CPU 1k runs + 4 CUDA 10k runs)

All 9 CPU 1k runs (`fast_baseline`, `fast_head_wd001`, `fast_head_wd01`, `fast_head_row25`, `fast_head_bound25`, `fast_warmup200`, `fast_warmup500`, `fast_small_head`, `fast_bundle`) achieved **`sat99 = 0.00000%`** with `feature_norm_mean = 1.00000`, proving 1k updates is too short to distinguish Fast remedies. Only the **10k CUDA stress tests** (`5000` actor updates) separated them:

| Method (`methods.py:316-324`) | Updates (Actor) | `sat99` (%) | `sat95` (%) | `raw_abs_max` | `head_norm` | `max(\|\|w\|\|+\|b\|)` | `jac_mean` / `min` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fast_baseline` | GPU 10k (5000) | **51.46484** | 65.61687 | 8.04749 | 15.31912 | 9.53197 | 0.21295 / 0.00000 |
| `fast_head_wd01` (`wd=0.01`) | GPU 10k (5000) | **47.24121** | 63.20801 | 7.65304 | 14.66697 | 9.14854 | 0.22375 / 0.000001 |
| `fast_head_row25` (`\|\|w\|\|≤2.5`) | GPU 10k (5000) | **0.00814** | 6.42090 | 2.67138 | 5.00000 | 2.82822 | 0.38159 / 0.01895 |
| `fast_head_bound25` (`\|\|w\|\|+\|b\|≤2.5`) | GPU 10k (5000) | **0.00000** | 2.90527 | 2.40474 | 4.79213 | 2.50000 | 0.40009 / 0.03208 |

### 2(c). Exact Mathematical Explanation of the Fast Head Contrast

1. **Why `fast_head_bound25` (`methods.py:161-170`) achieved 0.00000% `sat99` across 10k CUDA updates**:
   - Because `SimbaV2Actor` enforces `||h||_2 = 1.0` (`fast_matd3_simbav2_fp32.py:231`), Cauchy–Schwarz gives a **strict per-dimension upper bound** on raw continuous logits `z_k = w_k^T h + b_k`:
     $$|z_k| \le \|w_k\|_2 \|h\|_2 + |b_k| = \|w_k\|_2 + |b_k| \le 2.5.$$
   - Scaling both `w_k` and `b_k` by `min(1, 2.5 / (||w_k||_2 + |b_k|))` (`methods.py:166-170`) guarantees `|tanh(z_k)| <= tanh(2.5) = 0.986614 < 0.99` and `sech²(z_k) >= 0.026592` everywhere (empirically `raw_abs_max = 2.40474`, `jac_min = 0.032083`, `0%` Jacobian rows `< 1e-6`).
2. **Why `fast_head_row25` (`bias_aware=False`) had residual drift (`sat99 = 0.00814%`)**:
   - Capping only `||w_k||_2 <= 2.5` held `head_norm = 5.00000` (`√(4 × 2.5²)`), **but left `head.bias` unconstrained**. Over 5000 actor updates, `max|b_k|` drifted to **`0.32822`**, pushing `max(||w_k||_2 + |b_k|) = 2.82822 > atanh(0.99) ≈ 2.64665`. Consequently `raw_abs_max` reached `2.67138` (`1 / 12,288` active components on RF2 exceeded `0.99`, and `sat95` more than doubled to `6.42090%` vs `2.90527%`).
3. **Why `fast_head_wd01` (`wd = 0.01`) still hit `47.24121%` `sat99`**:
   - Decoupled head decay (`methods.py:174-176`) multiplies `head` parameters by `(1 - lr · wd) = 1 - 3×10⁻⁴ × 0.01 = 0.999997` per actor step.
   - Across 5000 actor updates, pure multiplicative contraction is `(1 - 3×10⁻⁶)^5000 ≈ 0.9851` (a mere `1.5%` shrink), whereas Adam's outward step is `O(lr) = 3×10⁻⁴` per update (`~1.5` cumulative per weight element if sign-aligned). Thus `head_norm` still grew to `14.66697` vs baseline `15.31912` (`CLAIM_CHECK_V398_VI.md:57`).

### 2(d). V397 Context (BatchNorm, SafeTanh, Pre-Tanh L2)
- **BatchNorm** (`BAO_CAO_NGUYEN_NHAN_V397_VI.md:130-168`): Neither penultimate BN (`62.84%` vs V397 CPU baseline `68.90%`) nor hidden BN (`65.46%` CPU, `60.16%` GPU vs `73.15%` GPU baseline) prevented saturation, because BN affine scales and the linear output head remain uncapped.
- **TorchRL `SafeTanh`** (`BAO_CAO_NGUYEN_NHAN_V397_VI.md:48,138`): `69.3604%` `sat99` — prevents exact `±1.0` floating-point underflow, not `|a| > 0.99`.
- **Pre-tanh L2 (`matd3_benchmarl_fp32.py:808-818`)**: `λ=0.001` (`70.06%`) and `λ=0.1` (`54.80%`) failed; `λ=20` hit `0%` at 1k but re-saturated (`0.61%` with BN) at 10k; **`λ=100`** held `0%` across 10k GPU updates (both with and without BN, `max_abs_logit = 1.94–2.04`), proving BN was unnecessary—at the cost of heavily distorting the actor objective toward zero actions.

---

## 3. Why Online Convergence & GPU Repeatability Still Struggled in V398

### 3(a). Exact Forensic Cause of Large GPU Online Same-Seed Variance

In `audit/v398_method_trials/GPU_ONLINE_REPEATABILITY_V398.json`, three CUDA learner + CPU World runs with **identical** seed `44`, `learner_config`, `world_configs`, `sources_sha256`, `torch`, `warp`, `strict_fp32=True`, and CLI produced massive variance:

| Run (CUDA learner / CPU World, seed 44, 1000 critic updates) | `sat95` (%) | `sat99` (%) | `max(\|\|w\|\|+\|b\|)` | Eval Return (4 worlds) | Coverage | Energy (J) |
|---|---:|---:|---:|---:|---:|---:|
| `GPU_ONLINE_FAST_BASELINE_1000` | 0.7487 | 0.0000 | 2.3048 | **-6,891.32** (±1437.89) | **0.5500** | 351,899.6 |
| `GPU_ONLINE_FAST_BASELINE_REPEAT_1000` | 8.4635 | 0.0000 | 2.3000 | **-17,828.04** (±525.81) | **0.1833** | 257,430.3 |
| `GPU_ONLINE_FAST_HEAD_BOUND25_1000` | 0.4883 | 0.0000 | 2.2280 | **-17,998.08** (±440.63) | **0.3000** | 230,062.9 |

**Exact code-level root cause**:
1. **Deterministic CUDA algorithms are never enabled**: `configure_strict_fp32()` (`baselines_clean/unified_e2e_train_eval_2xt4.py:109-117`) disables TF32 and `cudnn.benchmark`, **but omits `torch.use_deterministic_algorithms(True)`** and `CUBLAS_WORKSPACE_CONFIG`.
2. **Non-deterministic CUDA `atomicAdd` inside C51 Bellman projection**: `c51_categorical_projection()` (`baselines_clean/fast_matd3_simbav2_fp32.py:493-495`) executes:
   ```python
   proj = torch.zeros_like(flat_probs)
   proj.scatter_add_(dim=-1, index=l, src=flat_probs * l_weight)
   proj.scatter_add_(dim=-1, index=u, src=flat_probs * u_weight)
   ```
   On CUDA, `Tensor.scatter_add_` uses non-deterministic floating-point `atomicAdd` when multiple atoms project onto the same bin (`l` or `u`, especially at clamped boundaries `v_min`/`v_max`), producing ULP-level differences between runs. Non-deterministic CUDA backward reductions further contribute.
3. **Trajectory & CPU control proof**:
   - At `cu=0` and `cu=1`, all three GPU runs are **bitwise identical** (`raw_abs_max=0.157`, `hnorm=1.1484`, `r_ent=1.5111`).
   - By `cu=200`, `FAST_BASELINE` and `FAST_HEAD_BOUND25` still match (`raw_abs_max=0.9557`, `hnorm=1.8941`), while `FAST_BASELINE_REPEAT` has already diverged (`raw_abs_max=0.9724`, `hnorm=1.8923`)—when `max(||w||+|b|) ≈ 1.00 << 2.5`.
   - On **CPU**, where `scatter_add_` is deterministic, `CPU_ONLINE_FAST_BASELINE_1000` and `CPU_ONLINE_FAST_HEAD_BOUND25_1000` are **100% bitwise identical** through all 1000 updates (`return -14,141.988`, `coverage 0.6167`, `CPU_ONLINE_BOUND_IDENTITY_CHECK.json`).
4. **Chaotic closed-loop amplification**: A 1-ULP GPU perturbation in critic/actor weights shifts discrete route logits across an `argmax` boundary in `masked_st_gumbel_softmax` (`matd3_benchmarl_fp32.py:62`), changing UAV trajectories/deliveries in `BridgedWarpCPUEnv.step()`, which feeds back into online `EmpiricalObsNormalizerFP32` / `ReturnScaledRewardNormalizerFP32` (`unified_e2e_train_eval_2xt4.py:1530`) and the replay buffer, causing an `~11,000`-point return swing on the same seed.
5. **Telemetry gap**: `projection_activation_counter_available: false` (`GPU_ONLINE_REPEATABILITY_V398.json:48`), and only `1` training seed was run (`4` eval worlds ≠ 4 training seeds).

### 3(b). Why Anti-Saturation Alone Did Not Yield Strong Online Task Improvement in 1000 Steps

1. **Severely under-budgeted online training**: `run_online.py:23,106-110` runs only `1,032` outer steps × `8` envs = `8,256` transitions (`32` warmup + `1,000` critic / `500` actor updates at `UTD=1`, `horizon=128`, ~8 episodes/env)—orders of magnitude short of convergence for 6-UAV hybrid continuous+discrete CTDE MARL.
2. **Preventing saturation ≠ learning a good policy**:
   - In CPU online runs, `canonical_sop` drove `sat99` from `87.5%` to **`0.0%`**, yet **worsened** return (`-29,182.44` vs `-27,796.00`) and halved coverage (`0.1667` vs `0.3333`) while collapsing `route_entropy_mean` to `0.00736` (and retaining `raw_abs_max = 9.0414`, `jac_mean = 0.06513`).
   - Across **all 7 online runs** (CPU and GPU, Canonical and Fast), `eval_collision_rate` (unsafe geometry risk flag) remained **`1.0000`** (`RESULT_TABLES_V398.md:65-78`), showing the policies have not yet learned basic spatial safety.
3. **Head bound barely/never triggered in 1000 online steps**: In `fast_head_bound25` online, `max(||w||+|b|)` stayed below `2.5` at all sampled checkpoints (`2.0102` CPU, `2.2280` GPU). Thus `fast_head_bound25` is a **long-horizon stability guard** (whose value manifests at 5k–10k+ updates), not a 1k-step convergence accelerator.
4. **Unresolved RL/MDP bottlenecks**: Extreme reward dynamic range (`[-200, +1312]`), `~10^3–10^4×` RF-energy vs. mission-reward imbalance, non-stationary online normalizer statistics during early steps, uncalibrated critic Q-bias (`true_q_bias_measured=false`), and coupled continuous/discrete gradient interference remain open even when `sat99 = 0%`.
