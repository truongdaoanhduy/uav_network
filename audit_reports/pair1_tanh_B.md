# Independent Audit Report — Agent 1B (Tanh Saturation, Data/Scenario & Online Dynamics)

**Audit Scope:** `/working_dir/c_1576c711e877ab7e/work_v398/`  
**Date:** 2026-12-12  
**Audited Artifacts:** `docs/v398_method_trials/BAO_CAO_THU_TUNG_PHUONG_PHAP_V398_VI.md`, `docs/v398_method_trials/CLAIM_CHECK_V398_VI.md`, `audit/v398_method_trials/EXPERIMENTS_V398.csv`, `audit/v398_method_trials/GPU_ONLINE_REPEATABILITY_V398.json`, `audit/v398_method_trials/methods.py`, `audit/v398_method_trials/run_online.py`, `audit/v398_method_trials/run_one.py`, `baselines_clean/matd3_benchmarl_fp32.py`, `baselines_clean/fast_matd3_simbav2_fp32.py`, `baselines_clean/actor_feature_norm_fp32.py`, `baselines_clean/unified_e2e_train_eval_2xt4.py`, `baselines_clean/zero_drift_adam_fp32.py`, `baselines_clean/zero_drift_distributional_fp32.py`, `baselines_clean/normalization_fp32.py`, `baselines_clean/gpu_ring_replay_1m_fp32.py`, `scripts/gpu/one_hop_reward_v393.py`, `scripts/gpu/train_joint_radio_v345.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`, `audit/v396_matd3_followup/mixed_world_adapter.py`, and raw JSON evidence in `audit/v397_followup/evidence/` & `audit/v398_method_trials/evidence/`.

---

## 1. Root-Cause Attribution: Input/Output Data vs. Scenario vs. Model & Optimizer

Tanh saturation in Neighbor82 MATD3 is **not** a single-cause artifact, nor is it caused by corrupted/NaN replay data. Quantitative decomposition across the 34 CPU isolated trials (1,000 critic / 500 actor updates, fixed replay SHA256 `7f63dea2...`) and 6 GPU stress trials (10,000 critic / 5,000 actor updates) separates the contributions into three distinct layers:

### 1.1 Input/Output Data Scale & DC Bias (Secondary Amplifier: ~14–34 percentage points)
- **Data Integrity:** The 512-transition real Warp replay (`(64, 8, 6, 90)`) has `0` NaNs/Infs, bounded observations in `[-1.8134, +1.6840]` (`mean = 0.5268`, `std = 0.5331`), and `24` constant `+1.0` mask/padding dimensions (`indices 9, 26–46, 77, 82`; `audit/v397_followup/evidence/REAL_REPLAY_INPUT_AUDIT.json:6-29, 668-694`). Raw rewards span `[-200.1466, +1312.2681]` (`mean = -19.2926`, `std = 169.1846`; `REAL_REPLAY_INPUT_AUDIT.json`, `reward` block).
- **Quantified Impact on Canonical MATD3 (`EXPERIMENTS_V398.csv:2-17`):**
  - Baseline `sat99`: **85.60%** (`feature_norm = 32.14`, `raw_abs_max = 16.94`).
  - `canonical_center` (DC removal only): **71.69%** (**-13.91 pp**), yet `raw_abs_max` rises to `23.73`.
  - `canonical_obsnorm` (Welford obs normalization): **53.77%** (**-31.84 pp**), `feature_norm = 21.75`.
  - `canonical_returnnorm` (return-scaled reward): **62.78%** (**-22.83 pp**), `q1_policy_minus_replay` drops from `366.80` to `0.54`, `raw_abs_max` drops to `8.31`.
  - `canonical_obs_returnnorm` (both): **51.58%** (**-34.03 pp**), `feature_norm = 18.94`.
- **Verdict:** Unnormalized DC-biased observations and large unscaled rewards (`std = 169.18`) accelerate feature/Q-value growth and explain roughly **one-third** of 1k-step saturation, but eliminating both still leaves **51.58%** `sat99` in Canonical MATD3.

### 1.2 Scenario Reward & Action Geometry (Structural Directional Pressure)
- **Reward Scale Imbalance (Zhang Cognition/Penalty vs. RF Energy):**
  - Global mission reward uses Zhang Eq.(27)/(28) with `OMEGA1_V288 = 30.0` and `OMEGA2_V288 = 10.0` summed across `NUM_CELLS = 400` cells (`research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:18-20`), producing single-step rewards up to `+1312.27` and boundary/safety penalties down to `-200.15`.
  - Radio/network shaping in `scripts/gpu/one_hop_reward_v393.py:31, 54-58` and `scripts/gpu/train_joint_radio_v345.py:105` applies:
    $$\text{shaping} = 2.0 \cdot \text{novel\_entries} + 0.2 \cdot \text{peer\_novel\_entries} - 10.0 \cdot \text{avoidable\_energy\_J} - 0.02 \cdot \text{tries}$$
  - Under Neighbor82 RF bounds (`P_MIN_W = 0.025 W`, `P_MAX_W = 0.100 W`; `baselines_clean/unified_e2e_train_eval_2xt4.py:61-62`), max avoidable TX power delta per UAV is `0.075 W`. Across 6 UAVs with millisecond-scale 82-byte HELLO/DATA airtime, `-10.0 * avoidable_energy` is typically $O(10^{-3}\text{–}10^{-1})$ per step—**2 to 5 orders of magnitude smaller** than Zhang cognition (`+10` to `+1312`), safety penalties (`-200`), or even a single novel GCS evidence delivery (`+2.0`). Because higher RF power strictly increases SINR/range and delivery probability at negligible reward cost, the true MDP gradient on RF channels (`hello_power`, `data_power`) is **monotonically outward toward `+1` (`0.100 W`)**.
  - This matches empirical per-channel saturation: at 10,000 GPU updates in `FastMATD3SimbaV2` baseline, RF channels hit **85.97%** and **84.34%** `sat99` vs. **17.09%** and **18.46%** for XY motion (`BAO_CAO_THU_TUNG_PHUONG_PHAP_V398_VI.md:114`).
- **XY Unit-Disk Projection Geometry (`baselines_clean/matd3_benchmarl_fp32.py:163-167`):**
  - `apply_continuous` projects `xy2 = xy2 / max(1.0, ||xy2||_2)`. Outside the unit disk, radial derivative is identically `0` while tangential derivative scales as `1/||xy2||_2` (`CLAIM_CHECK_V398_VI.md:45`). In `CPU_CAUSAL_BASELINE_GRADIENT_1000.json:246, 336, 516`, `executed_xy_norm_mean` hits `1.000` by update 100 and remains `~0.998–1.000`, so XY components sit on the disk boundary where radial Q-gradients vanish and `tanh` further attenuates pre-projection logits.
  - Replacing box-tanh + disk projection with `radial` tanh (`methods.py:70-76`) only reduces `sat99` from `85.60%` to `52.40%` (`EXPERIMENTS_V398.csv:16`), because RF channels still use scalar `tanh` and radial `sech²(r)` still vanishes for large `r`.

### 1.3 Actor/Critic Architecture & Adam Optimizer (Primary Necessary & Sufficient Mechanism)
- **Persistent Outward Gradient + Unbounded Feature/Head Norm:**
  - Even with a **frozen random critic** (`critic_lr = 0`), Canonical MATD3 still reaches **61.70%** saturation (`BAO_CAO_THU_TUNG_PHUONG_PHAP_V398_VI.md:47`), proving critic overestimation or large learned Q-values are *not* required.
  - On the real backward pass at update 1000 (`CPU_CAUSAL_BASELINE_GRADIENT_1000.json`), `62.17%` of active values (`67.90%` of non-zero) experience outward Q-gradient pressure. Without feature/head bounds, Canonical penultimate feature norm explodes from `2.27` → `32.14` (1k CPU) → `41.93` (10k GPU), driving `raw_abs_max` to `16.94` (1k) and `60.60` (10k GPU), where `63.71%` of executed mapping Jacobian rows fall below `1e-6` (`EXPERIMENTS_V398.csv:2, 40`).
- **Architecture Controls Dominate Individual Ablations (`EXPERIMENTS_V398.csv`):**
  - **LayerNorm (`canonical_layernorm`):** **27.03%** `sat99` (**-58.58 pp**, `feature_norm = 12.60`, `0%` Jacobian rows `< 1e-6`). Note: `methods.py:199-201` applies LayerNorm to **both actor and critic**, confounding actor-only vs. critic-stabilization effects.
  - **Shared vs. Split Trunk (`canonical_split`):** **73.26%** (**-12.35 pp**) — shared trunk with discrete route logits contributes modestly, not primarily.
  - **Adam & LR Controls:** `actor_lr = 1e-4` cuts `sat99` to **44.14%** (**-41.46 pp**); `adam_eps = 1e-4 / 1e-3` only reduces `sat99` to **74.39% / 64.51%** (`EXPERIMENTS_V398.csv:6-7, 13`). Adam's per-parameter normalization amplifies tiny post-tanh gradients (`sech²(z) << 1`) whenever `v_hat` shrinks, sustaining outward drift even in saturated regions.
  - **Hyperspherical Trunk Alone Is Insufficient Over Long Horizons:** In `FastMATD3SimbaV2` (`feature_norm = 1.0` strictly), `sat99` is `0%` at 1k updates (`head_norm = 5.05`), but by 10k GPU updates `head_norm` grows to `15.32` (`max(||w||+|b|) = 9.53`), driving `sat99` back up to **51.46%** (`EXPERIMENTS_V398.csv:27, 42`). Decoupled head weight decay `0.01` barely slows it (`47.24%`, `head_norm = 14.67`; `EXPERIMENTS_V398.csv:45`). Only **bias-aware head projection** (`||w_k||_2 + |b_k| <= 2.5`) maintains `0.0%` `sat99` and `min(J_row) = 0.0321` through 10,000 updates (`EXPERIMENTS_V398.csv:43`).

| Root-Cause Layer | Key Mechanism | Measured 1k/10k Effect (`sat99`) | Verdict |
|---|---|---|---|
| **Data Scale / DC Bias** | 24 const `+1` dims, obs mean `0.53`, reward `std=169.2` | Centering `-13.9 pp`, Obs+RetNorm `-34.0 pp` (still `51.6%`) | Secondary amplifier |
| **Scenario Geometry** | Zhang `+1312` / `-200` vs RF energy `~10^-2`; XY disk | RF channels saturate to `84–86%` at 10k in Fast; XY `17–18%` | Structural outward slope on RF |
| **Model & Optimizer** | Unbounded trunk (`41.9`) / head (`15.3`) + Adam step amplification | LN `-58.6 pp`; SimbaV2 + bias-aware head cap `2.5` → `0.0%` at 10k | **Primary mechanism** |

---

## 2. Audit of V398 `methods.py` & Production Integration Gaps

### 2.1 Why `methods.py` Refuses Checkpoint Save/Load
- `audit/v398_method_trials/methods.py:179-180, 266-267` binds `_reject_checkpoint` to `agent.save` and `agent.load`, raising `RuntimeError('audit trial cannot save/load a production checkpoint')`.
- **Structural reasons:** `build_trial()` monkey-patches `agent.actor = ActorTrialAdapter(agent.actor, spec)` (`line 211`, shifting parameter keys under `actor.base.*`), mutates `mlp.net` in-place (`modify_mlp`, `SplitMLP`, `lines 199-203`), attaches non-serialized closures (`preprocess`, `_build_state`, `actor_opt.step`, `update`, `lines 225-265`), and attaches ad-hoc `obs_norm`/`rew_norm` onto `CanonicalMATD3FP32` (`lines 204-205`). None of `TrialSpec` is stored in `agent.cfg`.
- **Bypass Hole in Runner:** `baselines_clean/unified_e2e_train_eval_2xt4.py:959-1010` (`save_full_checkpoint`) serializes `agent.state_dict()` and `asdict(agent.cfg)` directly **without calling `agent.save()`**. `run_online.py:112` relies on `assert options.checkpoint_dir is None` to avoid hitting this, so any future caller passing `--checkpoint-dir` with a `methods.py` trial would silently emit a corrupt/un-resumable full-session checkpoint.

### 2.2 Bugs & Limitations in `audit/v398_method_trials/methods.py`
1. **Hardcoded `cont_dim=4` in `project_head_` (`methods.py:191, 221, 244`):** `project_head_(agent.actor.head, 4, ...)` ignores `agent.cont_dim`; enabling 5-channel `learned_ack_power_v392=True` would leave the 5th continuous channel (ACK power) unprojected.
2. **Asymmetric `masked_head_decay_` decays discrete route head (`methods.py:174-176`):** `for p in head.parameters()` decays all `cont_dim + disc_dim = 12` rows (both weights and biases, including the 8 discrete route logits), whereas `project_head_` (`lines 162-170`) only touches `[:cont_dim]`.
3. **Dead parameters in `SplitMLP` (`methods.py:80-90, 202-203`):** `SplitMLP` deep-copies the full `12`-output `mlp.net` twice and slices `cont_net(x)[..., :4]` and `disc_net(x)[..., 4:]`, leaving 8 unused output rows in `cont_net[-1]` and 4 unused rows in `disc_net[-1]`. Moreover, `ActorTrialAdapter.head` (`lines 118-119`) only exposes `cont_net[-1]`, so `head_decay` does not match the non-split behavior.
4. **`actor_update_count` increments on all-invalid batches (`methods.py:237-245`):** `agent.actor_update_count += 1` executes unconditionally inside `step(active)` even when `active` is `False` (where `ZeroDriftMaskedAdamFP32` is a bitwise no-op).
5. **No projection activation counter (`methods.py:161-171`, `GPU_ONLINE_REPEATABILITY_V398.json:48`):** `project_head_` does not track whether `scale < 1.0` ever fired between telemetry checkpoints.
6. **Actor+Critic confounding in `modify_mlp` (`methods.py:199-201`):** `layer_norm` and `activation` (`silu`/`elu`) are applied to both `agent.actor.mlp` and `agent.critic.q1/q2`, so `canonical_layernorm` / `canonical_silu` are joint actor+critic modifications.
7. **Shared-only restriction (`methods.py:192, 230-231`):** Hardcodes `share_param=True` and constructs `ZeroDriftMaskedAdamFP32` with `num_agents=0`; independent actors (`share_param=False`) are unsupported.
8. **Gumbel `tau` anneals during `critic_warmup` (`methods.py:251-263`, `fast_matd3_simbav2_fp32.py:685-693`):** Because `agent.update_steps` increments during warmup while `policy_delay` is temporarily set to `10**18`, `FastMATD3SimbaV2FP32.current_gumbel_tau` anneals even when the actor is frozen.

### 2.3 Subtle Bugs & Production Gaps in `baselines_clean/`
- **`actor_feature_norm_fp32.py` (`lines 14-27`) & `matd3_benchmarl_fp32.py` (`lines 290-291, 868-869`):**
  - **No head weight/bias bound:** `UnitNormActorFeatures` normalizes penultimate activations `h` to unit L2 norm (`eps=1e-8`), but leaves the final `Linear` weights/biases unbounded (V397 showed `actor_feature_norm` alone reverts to `35.38%` `sat99` at 10k CPU updates; `BAO_CAO_THU_TUNG_PHUONG_PHAP_V398_VI.md:178`).
  - **Shared continuous+discrete coupling:** Normalizing shared `h` constrains discrete route logit norms alongside continuous logits.
  - **Silent `state_dict` key collision:** `normalize_actor_features()` preserves identical parameter keys (`"0", "2", "4"`) because `UnitNormActorFeatures` is parameterless. While `CanonicalMATD3FP32.load()` (`matd3_benchmarl_fp32.py:868-869`) and `_CHECKPOINT_CONFIG_KEYS` (`unified_e2e_train_eval_2xt4.py:84`) guard config mismatches, `load_actor_weights()` (`unified_e2e_train_eval_2xt4.py:944-953`) has no architecture check.
- **`pre_tanh_l2_weight` in `matd3_benchmarl_fp32.py` (`lines 522-524, 808-818`):**
  - **Per-agent weighting bug when `share_actor=False`:** In counterfactual mode (`lines 805-806`), `actor_loss` averages `per_agent_loss` equally across agents (`1/N` each, normalized by each agent's own alive count `m.sum(dim=0)`), whereas `pre_tanh_l2_penalty` (`lines 814-817`) pools across all `(B, N, C)` divided by global `reg_mask.sum()`. An agent alive for more steps in a batch receives disproportionately larger L2 regularization relative to its Q-loss than a sparsely alive teammate.
  - **Unnormalized Q-scale mismatch:** Because `CanonicalMATD3FP32` lacks reward normalization, `Q1` grows to `O(10²–10³)`, swamping fixed small `pre_tanh_l2_weight` (e.g., `1e-3` leaves `70.70%` `sat99`).
- **Production `FastMATD3SimbaV2FP32` (`baselines_clean/fast_matd3_simbav2_fp32.py`) Inventory:**
  - **`ZeroDriftMaskedAdamFP32`: PRESENT** (`lines 34, 669-676`), paired with `normalize_active_hyperdense_weights_` (`lines 914, 991`) and `polyak_active_distributional_` (`lines 995-996`). *(Bug: module docstring at `line 18` is stale and still claims `Adam(fused=is_cuda)` and `torch._foreach_*`.)*
  - **`head_bound` (bias-aware `||w_k||_2 + |b_k| <= R`): MISSING.** `normalize_active_hyperdense_weights_` (`zero_drift_distributional_fp32.py:22-23, 30-41`) explicitly skips `SimbaV2Actor.head` (`nn.Linear` / `_BatchedOutputLinear`), leaving production `FastMATD3SimbaV2FP32` vulnerable to long-horizon head-growth saturation (`51.46%` `sat99` at 10k updates).
  - **`critic_warmup`: MISSING** from both `FastMATD3SimbaV2Config` (`lines 511-560`) and `MATD3Config` (`matd3_benchmarl_fp32.py:430-465`); `unified_e2e_train_eval_2xt4.py` only has `--warmup-outer-steps` (replay collection warmup, not critic-only warmup).
  - **`pre_tanh_l2_weight`, `head_decay`, `small_head`, CLI flags:** All missing for `fast_matd3_simbav2` (`unified_e2e_train_eval_2xt4.py:839-844, 1927-1930` explicitly reject `matd3_*` flags for non-`matd3` algos).
  - **Upstream FastTD3/SimbaV2 architecture gap:** Local `SimbaV2Actor.head` (`lines 293, 296`) is a plain `Linear` layer rather than FastTD3's `HyperDense`+`Scaler` predictor (`CLAIM_CHECK_V398_VI.md:67`).

---

## 3. GPU Online Repeatability & Non-Determinism Root Cause

In `GPU_ONLINE_REPEATABILITY_V398.json:51-91`, two identical-seed (`seed=44`), identical-config, strict-FP32 RTX 3060 runs of `fast_baseline` (`GPU_ONLINE_FAST_BASELINE_1000` vs. `GPU_ONLINE_FAST_BASELINE_REPEAT_1000`) produced drastically different outcomes:
- `return_mean`: **-6,891.32** (std `1,437.89`) vs. **-17,828.04** (std `525.81`)
- `coverage`: **0.550** vs. **0.183**
- `sat95_pct`: **0.75%** vs. **8.46%**
- Meanwhile, `GPU_ONLINE_FAST_HEAD_BOUND25_1000` (whose `max(||w||+|b|) = 2.228 < 2.5`, so the head projection was mathematically a no-op at every recorded checkpoint) yielded `return_mean = -17,998.08`, `coverage = 0.300`.

### 3.1 Exact Non-Deterministic CUDA Mechanisms (Why CPU Was Bitwise Identical but GPU Diverged)
1. **Strict FP32 Does Not Enable Deterministic CUDA Algorithms:**
   - `baselines_clean/unified_e2e_train_eval_2xt4.py:109-117` (`configure_strict_fp32()`) disables TF32 and `cudnn.benchmark`, and `run_online.py:39` sets `torch.manual_seed(a.seed)`, **but neither calls `torch.use_deterministic_algorithms(True)`, neither sets `torch.backends.cudnn.deterministic = True`, and neither sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`**.
2. **Primary Non-Deterministic Kernel — `scatter_add_` in C51 Projection (`fast_matd3_simbav2_fp32.py:493-495`):**
   - `c51_categorical_projection()` executes:
     ```python
     proj.scatter_add_(dim=-1, index=l, src=flat_probs * l_weight)
     proj.scatter_add_(dim=-1, index=u, src=flat_probs * u_weight)
     ```
   - On CUDA, PyTorch's `scatter_add_` uses **non-deterministic floating-point `atomicAdd`**. Because `gamma = 0.99 < 1` contracts the 101-atom support `[-10, 10]` and clamping piles tail mass onto bins `0` and `100`, multiple source atoms collide on identical target bins on **every critic update**, producing warp-schedule-dependent FP32 rounding order.
   - Additional non-deterministic CUDA paths without deterministic mode: cuBLAS `sgemm` backward reductions (`F.linear`) and parallel reductions (`sum`, `mean`, `l2normalize`/`vector_norm`, `log_softmax`).
   - *(Note: `GpuRingReplayFP32.add_step` at `gpu_ring_replay_1m_fp32.py:150-154, 177, 331` already eliminated duplicate-index write races via per-env `_nonboundary_sink_slots`, so replay writes are not the culprit.)*
3. **Closed-Loop Trajectory Evidence (Step 0/1 Exact Match → Step 200 Divergence):**
   - Field-by-field diff of the raw JSONs shows `GPU_ONLINE_FAST_BASELINE_1000` and `GPU_ONLINE_FAST_BASELINE_REPEAT_1000` have **0 differing fields** at `critic_updates = 0` and `critic_updates = 1` (before the first actor update at step 2), but **31 differing fields** by `critic_updates = 200`.
   - Crucially, `rew_scale` at `step = 200` is `3140.1965` (`BASELINE`), `3140.1956` (`HEAD_BOUND25`), and `3130.5969` (`BASELINE_REPEAT`). Because `rew_scale` depends solely on rewards returned by the deterministic CPU Warp World (`BridgedWarpCPUEnv`, `mixed_world_adapter.py:22-35`), this proves the two baseline runs were **already executing different actions in the CPU World before step 200**.

### 3.2 Chaotic Discrete-Action Amplification & Insufficient Online Budget
1. **Discrete Route Bifurcation:** In `FastMATD3SimbaV2FP32.act()` (`fast_matd3_simbav2_fp32.py:793-798`), `masked_st_gumbel_softmax` applies `argmax` over 8 discrete routes for `8 envs × 6 agents = 48` decisions per step. A `~1e-7` (1-ULP) CUDA drift in `disc_logits` crossing a single near-tie flips a discrete TX route in `OneHopWorldV365`, immediately bifurcating IEEE 802.11 CSMA/CA backoff/collision state, belief updates, and step rewards (`[-200, +1312]`).
2. **1,000-Step Budget Is Far Too Short for Credit Assignment or Comparison (`run_online.py:106-110`):**
   - `outer_steps=1032`, `warmup_outer_steps=32`, `num_envs=8`, `horizon=128`, `utd=1` yields only **8,256 total env-steps (~64.5 episodes)** and **500 actor updates**.
   - With `tau = 0.005`, `(1 - 0.005)^500 = 0.0816`: target networks still retain `8.2%` of random initialization, and `rew_scale` is non-stationarily climbing from `808.39` (step 1) to `~4000` (steps 400–1000), continuously shifting the effective C51 support.
   - Evaluating on only `eval_envs = 4` worlds for `1` training seed yields massive eval noise (`eval_return_std = 440.6–1437.9`), making single-seed 1k-step online return comparisons statistically meaningless.

---

## 4. Concrete Recommendations

1. **Port Bias-Aware Head Bound to Production `FastMATD3SimbaV2FP32`:** Add opt-in `actor_head_radius: float = 0.0` (with `actor_head_bias_aware: bool = True`), respecting `self.cont_dim` (not hardcoded `4`), supporting both `nn.Linear` and `_BatchedOutputLinear`, honoring `actor_active` zero-drift masking, and logging a device-resident `projection_activation_count` counter. Fix the stale docstring in `fast_matd3_simbav2_fp32.py:18`.
2. **Fix Subtle Bugs in `baselines_clean/` & `methods.py`:**
   - In `matd3_benchmarl_fp32.py:814-817`, compute `pre_tanh_l2_penalty` per-agent when `not self.share_actor` so regularization matches `per_agent_loss` weighting.
   - Add an optional `critic_warmup` parameter to `MATD3Config` and `FastMATD3SimbaV2Config` (freezing `gumbel_tau` annealing during warmup).
   - If `methods.py` is reused for further ablations, fix `cont_dim` hardcoding, restrict `masked_head_decay_` to `[:cont_dim]`, and guard `actor_update_count` on `active`.
3. **Eliminate GPU Non-Determinism & Expand Online Evaluation:**
   - Add a `--deterministic` mode in `unified_e2e_train_eval_2xt4.py` setting `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic = True`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and replacing `proj.scatter_add_` in `c51_categorical_projection` (`fast_matd3_simbav2_fp32.py:494-495`) with a deterministic matrix-multiply projection (`target_probs @ interp_matrix` or deterministic gather-sum) so C51 projection is bit-reproducible on CUDA.
   - Do not judge online task performance from 1 seed / 1,000 updates / 4 eval worlds; require multi-seed runs (`>= 3–5` seeds), longer horizons (`>= 10k–50k` updates after `rew_scale` stabilizes), and larger eval cohorts (`>= 32–64` eval worlds).
