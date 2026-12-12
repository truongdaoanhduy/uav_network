# Adjudicated Audit Report — Pair 1: Tanh Saturation, Online Convergence & GPU Repeatability (V398)

- **Role**: Arbiter 1 (Independent Adjudicator — 2-Agent Consensus + 3rd-Agent Primary-Source Verification)
- **Inputs**: `audit_v398/pair1_tanh_A.md` (Agent 1A), `audit_v398/pair1_tanh_B.md` (Agent 1B)
- **Verified Against**: `/working_dir/c_1576c711e877ab7e/work_v398/`
- **Date**: 2026-12-12

---

## 1. Consensus Findings (Agreed by Both 1A and 1B, Independently Verified)

| # | Consensus Finding | Exact `file:line` | Verified Numerical Proof |
|---|---|---|---|
| **C1** | **Replay data is clean and finite; saturation is NOT caused by NaNs/corrupt data.** | `audit/v397_followup/evidence/REAL_REPLAY_INPUT_AUDIT.json:6-29` | 512-transition real Warp replay (`(64, 8, 6, 90)`, SHA256 `7f63dea2...`): `0` NaN/Inf, `obs` in `[-1.8134, +1.6840]`, global `mean=+0.5268`, `std=0.5331`, `24` constant `+1.0` mask/padding dims (`9, 26–46, 77, 82`). |
| **C2** | **Input DC bias and unscaled reward range are secondary amplifiers (~14–34 pp), NOT the sole cause.** Actual V398 replay reward range is `[-200.15, +1312.27]` (mean `-19.29`, std `169.18`). | `baselines_clean/normalization_fp32.py:28-264`, `audit/v398_method_trials/EXPERIMENTS_V398.csv` | Canonical 1k CPU `sat99`: `baseline = 85.60%` → `canonical_center = 71.69%` (`-13.92 pp`) → `canonical_obsnorm = 53.77%` (`-31.84 pp`) → `canonical_returnnorm = 62.78%` (`-22.83 pp`) → `canonical_obs_returnnorm = 51.58%` (`-34.03 pp`). Over half of components still saturate. |
| **C3** | **Scenario reward imbalance (`10^2–10^5×` Zhang cognition/safety vs. RF energy) creates a structural outward slope on RF channels, and XY unit-disk projection has a radial dead-zone.** | `scripts/gpu/train_joint_radio_v345.py:105`, `scripts/gpu/one_hop_reward_v393.py:31,54-58`, `baselines_clean/matd3_benchmarl_fp32.py:163-171` | Energy term `-10 * avoidable_energy` is `O(10^-3–10^-1)` vs. mission rewards `[-200.15, +1312.27]`. At 10k GPU updates, `fast_baseline` `sat99` is `85.97% / 84.34%` on RF1/RF2 vs. `17.09% / 18.46%` on XY. Outside unit disk, `xy2 / ||xy2||_2` has zero radial derivative while preserving tangential derivative; `canonical_radial` still leaves `52.40%` `sat99`. |
| **C4** | **Primary root cause is Model + Algorithm + Optimizer: persistent outward critic gradient + zero restoring force + unbounded trunk/head norm + Adam gradient-scale invariance.** | `baselines_clean/matd3_benchmarl_fp32.py:224-239,455-456,782,808-818`, `baselines_clean/zero_drift_adam_fp32.py:63` | Even a **frozen random critic** (`critic_lr=0`) reaches **`61.70%` saturation** at 1k updates. At update 1k, `62.17%` of active components (`67.90%` of non-zero) experience outward Q-gradient. `canonical_baseline` penultimate `feature_norm` explodes to `32.14` (1k CPU) and `41.93` (10k GPU), `raw_abs_max = 60.60`, with `63.71%` of Jacobian rows `< 1e-6`. Raising Adam `eps` (`1e-4`/`1e-3`) still leaves `74.39%`/`64.51%`; splitting trunks (`canonical_split`) still leaves `73.26%`. |
| **C5** | **LayerNorm is the strongest single Canonical trunk stabilizer, while `FastMATD3SimbaV2` still saturates at 10k updates due to its unnormalized `SimbaV2Actor.head` (`nn.Linear`).** | `baselines_clean/fast_matd3_simbav2_fp32.py:253-303`, `baselines_clean/zero_drift_distributional_fp32.py:22-23,30-41`, `audit/v398_method_trials/EXPERIMENTS_V398.csv` | `canonical_layernorm` drops 1k CPU `sat99` from `85.60%` to `27.03%` (`-58.58 pp`, `feature_norm=12.60`, `0%` Jacobian rows `< 1e-6`). In `FastMATD3SimbaV2`, `feature_norm = 1.0` strictly, so `sat99 = 0%` at 1k, but by 10k GPU updates `head_norm` drifts to `15.32` (`max(\|\|w\|\|+\|b\|) = 9.53`), causing **`51.46%` `sat99`** (`65.62%` `sat95`). |
| **C6** | **Bias-aware head projection (`\|\|w_k\|\|_2 + \|b_k\| <= 2.5`) is the only verified zero-saturation guard for `FastMATD3SimbaV2` at 10k GPU updates.** | `audit/v398_method_trials/methods.py:161-176`, `audit/v398_method_trials/EXPERIMENTS_V398.csv` | At 10k GPU updates (5k actor updates): `fast_baseline = 51.46%`, `fast_head_wd01 = 47.24%` (`head_norm=14.67`), `fast_head_row25` (weight-only `\|\|w\|\|<=2.5`) = `0.00814%` (`max\|b\|=0.3282`, `max(\|\|w\|\|+\|b\|)=2.8282`), **`fast_head_bound25` (`\|\|w\|\|+\|b\|<=2.5`) = `0.00000%` `sat99`**, `sat95=2.91%`, `raw_abs_max=2.4047`, `jac_min=0.03208`. |
| **C7** | **Same-seed GPU online variance (`-6,891` vs `-17,828` return, `0.55` vs `0.183` coverage) is caused by CUDA non-determinism (specifically `scatter_add_` atomicAdd in C51 projection + missing deterministic CUDA flags) amplified by discrete route `argmax` bifurcation.** | `baselines_clean/unified_e2e_train_eval_2xt4.py:109-117`, `baselines_clean/fast_matd3_simbav2_fp32.py:493-496`, `audit/v398_method_trials/GPU_ONLINE_REPEATABILITY_V398.json` | `configure_strict_fp32()` disables TF32 and `cudnn.benchmark` but never enables `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic`, or `CUBLAS_WORKSPACE_CONFIG`. `c51_categorical_projection()` calls `proj.scatter_add_`. CPU online `fast_baseline` vs `fast_head_bound25` are 100% bitwise identical (`-14,141.99`, cov `0.6167`); GPU runs match at `cu=0,1` and diverge before `cu=200`. |
| **C8** | **1,000 online critic updates (500 actor updates, 8,256 env-steps, 1 seed, 4 eval worlds) is severely under-budgeted for online comparison, and `fast_head_bound25` never/barely triggered (`max(\|\|w\|\|+\|b\|) <= 2.228 < 2.5`).** | `audit/v398_method_trials/run_online.py:23,106-110`, `GPU_ONLINE_REPEATABILITY_V398.json:48` | `projection_activation_counter_available: False`. Anti-saturation is a long-horizon stability guard, not a 1k-step convergence shortcut. |

---

## 2. Adjudication of Unique and Disagreed Findings

Every finding reported by only 1A, only 1B, or with nuance/disagreement was verified directly against `work_v398/`:

| ID | Source | Finding Summary | Verdict | Arbiter Proof (`work_v398/`) |
|---|---|---|---|---|
| **U1** | 1A only | `EXPERIMENTS_V398.csv` contains 47 runs: 34 CPU fixed-replay + 6 CUDA fixed-replay + 4 CPU online + 3 CUDA online. | **CONFIRMED** | Direct CSV parse of `audit/v398_method_trials/EXPERIMENTS_V398.csv`: total `47` rows — `('False','cpu'): 34`, `('False','cuda:0'): 6`, `('True','cpu'): 4`, `('True','cuda:0'): 3`. |
| **U2** | 1A only | V397 context: BatchNorm (`62.84%` penult, `65.46%` CPU / `60.16%` GPU hidden), TorchRL `SafeTanh` (`69.3604%`), Reward `×0.01` (`55.2734%`), Pre-tanh L2 (`λ=20` re-saturates `0.61035%` w/ BN at 10k; `λ=100` holds `0%` at 10k). | **CONFIRMED** | Verified verbatim in `docs/v397_root_cause/BAO_CAO_NGUYEN_NHAN_V397_VI.md:11,46,48,132,135,138,141-142,156,163` (Vietnamese decimal commas). |
| **U3** | 1A only | `CanonicalMASACFP32` and `FlashMASACDistFP32` resist saturation via tanh `log_det = 2(ln 2 - u - softplus(-2u))` inward entropy force, and `FlashMASACDistFP32` uses `project_xy=False` + bijective `radial_tanh_xy`. | **CONFIRMED** | Verified in `baselines_clean/masac_benchmarl_fp32.py:449-450,614-616` and `baselines_clean/flash_masac_dist_fp32.py:89-121,548-555,750-751`. |
| **U4** | 1A only | `canonical_soft25` `0%` `sat99` is illusory (`raw_abs_max=15.9205`, `sat95=65.24%`, `jac<1e-6=2.03%`); `canonical_sop` re-saturates at 10k GPU (`0.03255%`, peak `0.92773%`) and degrades online CPU return (`-29,182.44` vs `-27,796.00`), halving coverage (`0.1667` vs `0.3333`) and collapsing `route_entropy_mean=0.00736`. | **CONFIRMED** | Verified directly in `EXPERIMENTS_V398.csv` and `evidence/CPU_ONLINE_CANONICAL_{BASELINE,SOP}_1000.json` (`last_eval` & `trajectory[-1]`). |
| **U5** | 1A only | Across all 7 online runs (CPU & GPU), `eval_collision_rate` remained `1.0000`. | **CONFIRMED** | Verified in `run_summary.last_eval.eval_collision_rate == 1.0000` across all 7 `*ONLINE*1000.json` files. |
| **U6** | 1A only | C51 support `[-10, 10]` bounds `E[Q]` but does not bound `\|\|∇_a Q\|\|`. | **CONFIRMED** | Mathematically exact (bounded expectation of a softmax over fixed atoms does not bound input sensitivity of logits); empirically confirmed by `fast_baseline` hitting `51.46%` `sat99` at 10k GPU updates. |
| **U7** | 1B only | `methods.py` blocks `agent.save`/`load`, but `unified_e2e_train_eval_2xt4.py:959-1010` (`save_full_checkpoint`) bypasses `agent.save()`, serializing `agent.state_dict()` directly; only `run_online.py:112` (`assert options.checkpoint_dir is None`) prevents corrupt checkpoints. | **CONFIRMED** | Verified in `methods.py:179-180,266-267`, `unified_e2e_train_eval_2xt4.py:981-987`, and `run_online.py:112`. |
| **U8** | 1B only | 8 bugs/limitations in `audit/v398_method_trials/methods.py`: (1) hardcoded `cont_dim=4` in `project_head_` (`L221,244`); (2) `masked_head_decay_` decays discrete logits too (`L174-176`); (3) `SplitMLP` dead output rows (`L80-90`); (4) `actor_update_count` increments on inactive batches (`L245`); (5) no projection counter; (6) `modify_mlp` modifies both actor & critic (`L199-201`); (7) `share_param=True` only (`L192,230`); (8) `current_gumbel_tau` anneals during `critic_warmup` (`L251-263`, `fast_matd3_simbav2_fp32.py:685-693`). | **CONFIRMED** | All 8 items verified line-by-line in `audit/v398_method_trials/methods.py` and `fast_matd3_simbav2_fp32.py:685-693`. Note: item (5) was also flagged by 1A. |
| **U9** | 1B only | Production `baselines_clean/` bugs: (1) `actor_feature_norm_fp32.py:19-27` preserves `state_dict` keys (`"0","2","4"`) and `load_actor_weights()` (`unified_e2e_train_eval_2xt4.py:944-953`) has no arch check (`strict=False`); (2) `pre_tanh_l2_weight` in `matd3_benchmarl_fp32.py:808-818` pools globally across `(B,N,C)` instead of per-agent when `share_actor=False`, mismatching `per_agent_loss` (`L805-806`); (3) stale docstring in `fast_matd3_simbav2_fp32.py:18` claiming `Adam(fused=is_cuda)` when `ZeroDriftMaskedAdamFP32` is already wired (`L34,669-676`); (4) `critic_warmup` missing from both configs, and `unified_e2e_train_eval_2xt4.py:839-844,1927-1930` rejects `matd3_*` flags for non-`matd3` algos. | **CONFIRMED** | All 4 items verified line-by-line in `baselines_clean/`. |
| **U10** | 1B only | `GpuRingReplayFP32.add_step` is NOT a non-determinism culprit because `_nonboundary_sink_slots` eliminates duplicate-index CUDA write races. | **CONFIRMED** | Verified in `baselines_clean/gpu_ring_replay_1m_fp32.py:150-154,177`. |
| **U11** | **Disagreement / Precision Slip** (1A vs 1B) | **State of `FAST_BASELINE` vs `FAST_HEAD_BOUND25` at `cu=200`:** 1A stated they *"still match (`raw_abs_max=0.9557`, `hnorm=1.8941`)"*; 1B noted `rew_scale` already differed (`3140.1965` vs `3140.1956`). | **1A PARTIAL / 1B CONFIRMED** | Direct diff of `evidence/GPU_ONLINE_FAST_{BASELINE,HEAD_BOUND25}_1000.json` at `cu=200` shows **13 differing fields**: `raw_abs_max = 0.955747` vs `0.955860`, `hnorm = 1.894085` vs `1.894058`, `rew_scale = 3140.1965` vs `3140.1956`. Both pairs (`B1 vs B2` and `B1 vs HB`) already diverged before `cu=200`. |
| **U12** | **Arbiter Discovery** (Missed by Both 1A & 1B) | **`FlashMASACDistFP32` has the EXACT same non-deterministic CUDA `scatter_add_` C51 projection bug.** | **CONFIRMED (NEW)** | `baselines_clean/flash_masac_dist_fp32.py:431-434` executes identical `proj.scatter_add_(dim=-1, index=l/u, ...)`, which both causes CUDA non-determinism AND raises `RuntimeError` under `torch.use_deterministic_algorithms(True)`. Must be fixed alongside `fast_matd3_simbav2_fp32.py:493-496`. |

---

## 3. Locked Production Fix Specification (Spec 1 — Phase-3 Coding Team)

### 3.1 Locked Root-Cause Ranking
1. **Rank 1 (Primary, Necessary & Sufficient) — Model, Algorithm & Optimizer**: Deterministic MATD3 actor loss `-Q1(s, π(s))` has zero inward restoring force; unbounded MLP trunk (`CanonicalMATD3`) or unbounded linear output head (`FastMATD3SimbaV2`) + Adam's `1/√v̂` scale invariance drives logits to `|z| >> 3` even under a frozen random critic (`61.70%` `sat99`).
2. **Rank 2 (Structural Directional Amplifier) — Scenario Reward & Action Geometry**: `10^2–10^5×` ratio between Zhang mission/safety rewards (`[-200, +1312]`) and RF energy penalty (`O(10^-3–10^-1)`) creates a near-monotonic outward slope on RF power channels (`84–86%` `sat99` at 10k GPU in Fast); XY unit-disk projection creates a radial zero-gradient dead-zone outside `||a_xy||_2 = 1`. *(Do NOT alter physical/reward equations in Spec 1; keep frozen environment contract intact.)*
3. **Rank 3 (Secondary Accelerator) — Input/Output Scaling**: `compact90` DC bias (`+0.5268`, 24 constant `+1.0` channels) and unscaled rewards (`std = 169.18`) contribute `~14–34 pp` of 1k-step saturation, but removing both still leaves `51.58%` `sat99`.

### 3.2 Backward-Compatibility Invariant (NON-NEGOTIABLE)
- All **default** config values and CLI flags MUST preserve exact vanilla behavior so `baselines_clean/test_baselines_and_replay.py` and `baselines_clean/test_unified_e2e_v395.py` pass **without modification**:
  - `use_layer_norm: bool = False` (Canonical MATD3 & Canonical MASAC)
  - `actor_head_bound_max: float = 0.0` (FastMATD3SimbaV2)
  - `critic_warmup_updates: int = 0` (Canonical MATD3 & FastMATD3SimbaV2)
  - `deterministic: bool = False` (Runner CLI)

### 3.3 Exact File-by-File Production Changes

#### A. `baselines_clean/matd3_benchmarl_fp32.py` (`CanonicalMATD3FP32`)
1. **Add `_BatchedLayerNorm(num_nets: int, features: int, eps: float = 1e-5)`**:
   - Per-agent learnable `weight` `(K, 1, F)` (ones) and `bias` `(K, 1, F)` (zeros), normalizing over `dim=-1` in strict FP32 (`mean`/`var(unbiased=False)`), so `share_param=False` gets true independent per-agent LayerNorm with zero cross-agent coupling.
2. **Extend `_SharedMLP` and `_BatchedEnsembleMLP` (`L224-261`)**:
   - Add `use_layer_norm: bool = False`. When `True`, insert `nn.LayerNorm(h)` (shared) or `_BatchedLayerNorm(num_nets, h)` (batched) after every hidden `Linear`/`_BatchedLinear` and before `nn.ReLU()` (never after the final output linear layer).
   - Propagate `use_layer_norm: bool = False` through `_MATD3Actor` and `_TwinCentralizedCritic`.
3. **Extend `MATD3Config` (`L430-465`)**:
   - Add `use_layer_norm: bool = False` and `critic_warmup_updates: int = 0`.
   - Validate `critic_warmup_updates >= 0`.
   - Enforce `use_layer_norm` match in `CanonicalMATD3FP32.load()` (`L868-875`).
4. **Fix `pre_tanh_l2_weight` per-agent weighting bug (`L808-818`)**:
   - When `not self.share_actor`: compute per-agent masked mean `(pre_tanh_logits.square() * reg_mask).sum(dim=(0, 2)) / reg_mask.sum(dim=(0, 2)).clamp_min(1.0)` and take `.mean()`, matching `per_agent_loss` (`L805-806`). Keep global pooling unchanged when `self.share_actor` is `True`.
5. **Implement `critic_warmup_updates` in `update()`**:
   - Gate actor update on `self.update_steps > self.cfg.critic_warmup_updates and self.update_steps % self.cfg.policy_delay == 0`.
   - During warmup (`self.update_steps <= self.cfg.critic_warmup_updates`), still perform target-critic Polyak update every `policy_delay` steps (`_foreach_polyak_update(self._target_critic_params, self._critic_params, self.cfg.tau, active=critic_active)`).

#### B. `baselines_clean/masac_benchmarl_fp32.py` (`CanonicalMASACFP32`)
1. **Reuse/mirror `use_layer_norm: bool = False`** from `matd3_benchmarl_fp32.py` (which `masac_benchmarl_fp32.py` already imports `_SharedMLP`, `_BatchedEnsembleMLP`, `_TwinCentralizedCritic` from):
   - Add `use_layer_norm: bool = False` to `MASACConfig` (`L207-241`), propagate to `_MASACActor` (`L161-187`) and `_TwinCentralizedCritic` (`L319-324`).
   - Enforce `use_layer_norm` match in `CanonicalMASACFP32.load()`.
   - Keeps strict vanilla default `use_layer_norm=False` while enabling symmetric `q1_layernorm` preset across both Canonical MATD3 and Canonical MASAC.

#### C. `baselines_clean/zero_drift_distributional_fp32.py` & `baselines_clean/fast_matd3_simbav2_fp32.py` (`FastMATD3SimbaV2FP32`)
1. **Confirm `ZeroDriftMaskedAdamFP32` + Fix Stale Docstring**:
   - `ZeroDriftMaskedAdamFP32` is already active (`fast_matd3_simbav2_fp32.py:34,669-676`); update stale module docstring at `L18` to document `ZeroDriftMaskedAdamFP32` instead of `Adam(fused=is_cuda)`.
2. **Add `project_active_actor_head_()` in `baselines_clean/zero_drift_distributional_fp32.py`**:
   - Signature: `project_active_actor_head_(head: nn.Module, cont_dim: int, radius: float, *, bias_aware: bool = True, active: torch.Tensor, activation_counter: Optional[torch.Tensor] = None) -> None`.
   - **Must use `cont_dim` dynamically (NEVER hardcoded `4`)** so 5-channel `learned_ack_power_v392=True` is protected.
   - **Shared `nn.Linear`** (`active` scalar bool):
     - `w = head.weight[:cont_dim]` `(C, H)`, `b = head.bias[:cont_dim]` `(C,)`.
     - `norm = torch.linalg.vector_norm(w, dim=-1) + (b.abs() if bias_aware else 0.0)`.
     - `scale = (float(radius) / norm.clamp_min(1e-12)).clamp_max(1.0)`.
     - Masked update: `w.copy_(torch.where(active, w * scale.unsqueeze(-1), w))`; if `bias_aware`: `b.copy_(torch.where(active, b * scale, b))`.
     - Zero-sync telemetry: if `activation_counter is not None`: `activation_counter.add_((active & (scale < 1.0).any()).to(dtype=torch.int64))`.
   - **Batched `_BatchedOutputLinear`** (`active` shape `(K,)` bool):
     - `w = head.weight[:, :, :cont_dim]` `(K, H, C)`, `b = head.bias[:, :, :cont_dim]` `(K, 1, C)`.
     - `norm = torch.linalg.vector_norm(w, dim=1) + (b.squeeze(1).abs() if bias_aware else 0.0)` `(K, C)`.
     - `scale = (float(radius) / norm.clamp_min(1e-12)).clamp_max(1.0)` `(K, C)`.
     - Masked update with `m3 = active.view(-1, 1, 1)`: `w.copy_(torch.where(m3, w * scale.unsqueeze(1), w))`; if `bias_aware`: `b.copy_(torch.where(m3, b * scale.unsqueeze(1), b))`.
     - Zero-sync telemetry: `activation_counter.add_((active.unsqueeze(-1) & (scale < 1.0)).any().to(dtype=torch.int64))`.
3. **Extend `FastMATD3SimbaV2Config` (`L511-560`)**:
   - Add `actor_head_bound_max: float = 0.0` (Q1 production guard = `2.5`), `actor_head_bound_bias_aware: bool = True`, and `critic_warmup_updates: int = 0`.
   - Validate `actor_head_bound_max >= 0.0` (finite) and `critic_warmup_updates >= 0`.
   - Register persistent buffer `self.register_buffer("head_bound_activation_count", torch.zeros((), dtype=torch.int64, device=self.device))`.
   - If `actor_head_bound_max > 0.0`, apply `project_active_actor_head_` once at init (before `deepcopy` to `target_actor`) and inside `update()` immediately after `normalize_active_hyperdense_weights_(self.actor, actor_active)` (`L991`).
4. **Implement `critic_warmup_updates` + Freeze Gumbel `tau` During Warmup**:
   - In `current_gumbel_tau` (`L685-693`), replace `self.update_steps` with `max(0, int(self.update_steps) - int(self.cfg.critic_warmup_updates))` so discrete exploration temperature does NOT anneal while actor is frozen.
   - In `update()`, skip actor update while `self.update_steps <= self.cfg.critic_warmup_updates`, while still running `polyak_active_distributional_(self._target_critic_params, self._critic_params, self.cfg.tau, critic_active)` every `policy_delay` steps.
5. **Deterministic C51 Projection (`fast_matd3_simbav2_fp32.py:493-496`)**:
   - Replace non-deterministic CUDA `scatter_add_` when `torch.are_deterministic_algorithms_enabled()` (or unconditionally via chunked deterministic `bmm` for zero atomicAdd divergence):
     ```python
     if torch.are_deterministic_algorithms_enabled() and flat_probs.is_cuda:
         # Chunked deterministic FP32 matmul projection (zero atomicAdd, bounded VRAM <= ~32MB)
         proj = torch.empty_like(flat_probs)
         wl = flat_probs * l_weight
         wu = flat_probs * u_weight
         chunk = 1024
         for start in range(0, flat_probs.shape[0], chunk):
             end = min(start + chunk, flat_probs.shape[0])
             oh_l = F.one_hot(l[start:end], num_atoms).to(dtype=torch.float32)
             oh_u = F.one_hot(u[start:end], num_atoms).to(dtype=torch.float32)
             proj[start:end] = (
                 torch.bmm(wl[start:end].unsqueeze(1), oh_l)
                 + torch.bmm(wu[start:end].unsqueeze(1), oh_u)
             ).squeeze(1)
     else:
         proj = torch.zeros_like(flat_probs)
         proj.scatter_add_(dim=-1, index=l, src=flat_probs * l_weight)
         proj.scatter_add_(dim=-1, index=u, src=flat_probs * u_weight)
     ```

#### D. `baselines_clean/flash_masac_dist_fp32.py` (`FlashMASACDistFP32`)
1. **Deterministic C51 Projection (`flash_masac_dist_fp32.py:431-434`)**:
   - Apply the **exact same** chunked deterministic `bmm` replacement in `c51_categorical_projection()` so `FlashMASACDistFP32` is also bit-reproducible and crash-free under `--deterministic` / `torch.use_deterministic_algorithms(True)`.

#### E. `baselines_clean/unified_e2e_train_eval_2xt4.py` (Runner, Presets & Determinism)
1. **Add Q1 Presets & Production Guard CLI Flags (all vanilla by default)**:
   - `--q1-preset {vanilla,q1_layernorm}` (default `"vanilla"`):
     - For `matd3` / `masac` with `q1_layernorm`: sets `use_layer_norm=True`.
     - For `fast_matd3_simbav2` with `q1_layernorm` (or explicit `--fast-head-bound-max 2.5`): sets `actor_head_bound_max=2.5`, `actor_head_bound_bias_aware=True`.
   - Explicit overrides:
     - `--use-layer-norm` (bool, default `False`; supported for `matd3` and `masac`).
     - `--fast-head-bound-max FLOAT` (default `0.0`; supported for `fast_matd3_simbav2`, must be finite and `>= 0`).
     - `--critic-warmup-updates INT` (default `0`; supported for `matd3` and `fast_matd3_simbav2`, must be `>= 0`).
   - Add all new flags (`q1_preset`, `use_layer_norm`, `fast_head_bound_max`, `critic_warmup_updates`, `deterministic`) to `_CHECKPOINT_CONFIG_KEYS` (`L78-85`) so resume contracts cannot silently mix vanilla and Q1-preset checkpoints.
2. **GPU Online Repeatability / Determinism Fix (`configure_strict_fp32` & CLI)**:
   - Add `--deterministic` CLI flag (default `False`).
   - Update `configure_strict_fp32(deterministic: bool = False)` (`L109-117`):
     - When `deterministic=True`: set `os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")` (must be invoked before first CUDA/cuBLAS call in `main()`), `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`, and `torch.use_deterministic_algorithms(True)`.
     - Seed Python `random`, NumPy, `torch.manual_seed(seed)`, and `torch.cuda.manual_seed_all(seed)` deterministically in `run_training_process()`.
   - Propagate `--deterministic` support to `audit/v398_method_trials/run_online.py` if used for follow-up repeatability checks.
3. **Checkpoint Safety & Telemetry**:
   - In `load_actor_weights()` (`L944-953`), switch fallback `load_state_dict(sd_dev, strict=True)` (instead of `strict=False`) so architecture mismatches (`use_layer_norm` / `actor_feature_norm`) fail loudly rather than silently loading mismatched weights.
   - Surface `head_bound_activation_count` in periodic training/final JSON logs for `FastMATD3SimbaV2FP32` (read only on host logging intervals, zero per-update sync).

### 3.4 Mandatory Verification Checklist for Phase-3 Coding Team
1. Existing regression suites pass untouched: `pytest baselines_clean/test_baselines_and_replay.py baselines_clean/test_unified_e2e_v395.py`.
2. New unit tests verify:
   - `CanonicalMATD3FP32` and `CanonicalMASACFP32` with `use_layer_norm=True` work for BOTH `share_param=True` and `share_param=False`, round-trip `save()`/`load()` and `save_full_checkpoint()`/`load_full_checkpoint()`, and reject vanilla↔LN checkpoint cross-loads.
   - `FastMATD3SimbaV2FP32` with `actor_head_bound_max=2.5` enforces `max(||w_k||_2 + |b_k|) <= 2.5 + 1e-6` for both `share_param=True` and `share_param=False` and `cont_dim=4` and `cont_dim=5`, preserves exact zero-drift on inactive agents, and increments `head_bound_activation_count` without host syncs.
   - `critic_warmup_updates > 0` freezes actor weights and `current_gumbel_tau` during warmup while updating target critic.
   - `c51_categorical_projection()` in both `FastMATD3SimbaV2FP32` and `FlashMASACDistFP32` matches `scatter_add_` within `<= 1e-6` on CPU/CUDA, runs cleanly under `torch.use_deterministic_algorithms(True)`, and two back-to-back `--deterministic` CUDA runs with identical seed produce **bitwise identical** trajectories and eval returns.
