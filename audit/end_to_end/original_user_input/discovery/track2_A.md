# Track 2A Audit Report: MATD3 & MASAC vs. BenchMARL / FastTD3 / FlashSAC

**Auditor:** Agent 2A (Independent MARL Algorithm Auditor)  
**Target Codebase:** `/working_dir/c_1576c711e877ab7e/work_v394_v2/uav_network/algorithms/`  
**Upstream Reference:** `/working_dir/c_1576c711e877ab7e/audit_v2/upstream_refs.md` (BenchMARL, FastTD3 arXiv:2505.22642, FlashSAC arXiv:2604.04539)  
**Scope:** Full line-by-line audit of 15 core/learner/baseline files (`matd3/learner.py`, `masac/learner.py`, `baselines/vanilla.py`, `baselines/vanilla_masac.py`, `baselines/benchmarl_matd3_reference.py`, `baselines/hybrid_matd3_v344.py`, `baselines/canonical_continuous.py`, `core/models.py`, `core/parallel_critics.py`, `core/action_utils.py`, `core/masked_adam_v383.py`, `core/precision.py`, `core/optimization.py`, `core/replay.py`, `core/one_hop_replay_v383.py`) plus `configuration/schema.py`, `core/critic_chunks.py`, `core/factorized_candidate.py`.

---

## 1. Executive Summary & Severity Matrix

Across the 15 audited files, the codebase contains **five distinct implementations** of MATD3 and **three distinct implementations** of MASAC that diverge substantially in mathematical formulation, alive-masking, termination semantics, hybrid action handling, numerical precision, and GPU execution efficiency. None of the existing implementations simultaneously satisfies (a) canonical FP32 BenchMARL/TD3/SAC mathematical fidelity, (b) bug-free Neighbor82 hybrid action & alive-masking semantics, and (c) FlashSAC/FastTD3 zero-sync GPU efficiency.

| ID | Category | Severity | Primary Files & Lines | Summary |
|---|---|---|---|---|
| **A1** | Alive-Masking | **P0 (Critical)** | `baselines/vanilla.py:298-353`, `baselines/vanilla_masac.py:131-199` | Complete absence of UAV alive masking (`obs[..., 9] > 0.5`) in acting, targets, actor loss, entropy, and `alpha` updates. |
| **A2** | Termination vs Truncation | **P0 (Critical)** | `baselines/vanilla.py:101,115,327`, `baselines/vanilla_masac.py:142,152` | Replay and Bellman targets use `dones` instead of `terminated`, zeroing bootstrap values on time-limit truncations. |
| **A3** | Hybrid Action Space | **P0 (Critical)** | `core/action_utils.py:21-38`, `configuration/schema.py:92`, `matd3/learner.py:115,164,190`, `masac/learner.py:99,126` | `canonical_continuous()` and `joint_action()` assume `continuous_dim in {2, 3}` (only last dim is RF power). Breaks Neighbor82 4D/5D (`XY + P_HELLO + P_DATA [+ P_ACK]`) by zeroing `P_HELLO`/`P_DATA` on dead UAVs instead of setting $P_{\min} = -1$. |
| **A4** | Physics/Critic Mismatch | **P0 (Critical)** | `matd3/learner.py:111-201`, `masac/learner.py:91-140`, `baselines/vanilla.py:248-343`, `baselines/vanilla_masac.py:67-168`, `baselines/canonical_continuous.py:189-254,366-437`, `baselines/benchmarl_matd3_reference.py:86-179` | Missing XY unit-disk projection $a_{xy} / \max(1, \|a_{xy}\|_2)$ in all learners except `HybridMATD3V344`. Critics train on unexecuted square $[-1, 1]^2$ corners ($\|a\| = \sqrt{2}$). |
| **A5** | Algorithmic Bug (MASAC) | **P0 (Critical)** | `baselines/canonical_continuous.py:413,436-439,304` | (1) Team-reward soft Bellman target subtracts only agent $i$'s entropy instead of $\sum_j \alpha_j \log \pi_j$; (2) actor update uses stale replay peer actions `act_cont` instead of current policy samples; (3) `log_alpha` is never clamped (overflow/underflow risk). |
| **A6** | Alive-Masking | **P1 (High)** | `baselines/benchmarl_matd3_reference.py:176-187` | Actor loss and `actor_pre_tanh_regularization * z.square().mean()` are unmasked; dead/retired UAVs receive weight updates and Adam momentum drift. |
| **A7** | Algorithmic Deviation (MATD3) | **P1 (High)** | `matd3/learner.py:100-107,160,169` | `target_actions()` uses stochastic ST-Gumbel-Softmax on discrete destinations instead of deterministic masked argmax; `_relaxed_destination()` takes `probs.clamp_min(1e-12).log()` and masks `probs == 0`, risking false masking of valid low-prob routes and adding Gumbel noise after `-1e9` fill. |
| **A8** | Precision / FP16 | **P1 (High)** | `baselines/vanilla.py:94-97,123-131` | `GPUHybridReplayBuffer` quantizes `obs`, `next_obs`, `state`, `next_state` to FP16 (~3 decimal digits), violating FP32 baseline fidelity. |
| **A9** | Algorithmic Bug (MASAC) | **P1 (High)** | `masac/learner.py:385-387,419-424` | Discrete entropy target `target_d` and `entropies_d` include single-option (`valid_count == 1`, SILENT-only) active states in denominator `count`, diluting `alpha_d` gradient by up to $10\times$. |
| **A10** | Numerical Stability | **P1 (High)** | `core/models.py:10`, `baselines/canonical_continuous.py:362` | `LOG_STD_MIN = -20` allows $\sigma \approx 2\times 10^{-9}$, causing extreme continuous `log_prob` spikes and alpha destabilization (vs. standard `[-5, 2]` in `vanilla_masac.py:35` / FlashSAC). |
| **A11** | GPU Sync / Throughput | **P0 (Critical)** | `baselines/hybrid_matd3_v344.py:101-348`, `baselines/benchmarl_matd3_reference.py:71-200`, `baselines/canonical_continuous.py:137-469`, `core/optimization.py:49-118`, `core/masked_adam_v383.py:30-48`, `core/one_hop_replay_v383.py:15-47` | **20–70+ blocking GPU-to-CPU syncs per update** (`bool(...)`, `.item()`, `torch.isfinite`, `.nonzero()`), 6× Python agent loops, 12 separate non-fused Adam optimizers, non-foreach Polyak loops, FP64 Adam step arithmetic on T4 GPU, and CPU-only replay (`JointTensorReplayV383`) with $O(\text{capacity})$ `np.choice(..., replace=False)`. |

---

## 2. Detailed Algorithmic & Mathematical Audit

### 2.1 `uav_network/algorithms/matd3/learner.py`

1. **Stochastic Gumbel Noise in TD3 Target Policy (`lines 160, 169`, `lines 100-107`):**
   - `target_actions()` computes `discrete = self._relaxed_destination(probs)`, which executes `F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)`.
   - In TD3 (Fujimoto et al. 2018; Ackermann et al. 2019), target policy smoothing is a bounded perturbation on continuous actions to smooth $Q(s', a')$; injecting full-temperature (`tau=1.0`) Gumbel categorical sampling into the Bellman target injects high-variance discrete routing noise into $y$, degrading value stability. Both `VanillaMATD3` (`baselines/vanilla.py:324-325`) and `HybridMATD3V344` (`baselines/hybrid_matd3_v344.py:242-245`) correctly use deterministic masked `argmax` for discrete target actions.
   - Furthermore, `DeterministicActor.forward()` (`core/models.py:139`) exponentiates masked log-probabilities to return `probs`, and `_relaxed_destination(probs)` (`matd3/learner.py:105-107`) computes `probs.float().clamp_min(1.0e-12).log()`, masks `probs == 0` with `-1.0e9`, and passes that to `F.gumbel_softmax`. This: (i) performs redundant `log(exp(log_softmax(...)))`, (ii) falsely masks valid destinations if `probs` underflows to `0.0`, and (iii) adds Gumbel noise *after* `-1e9` masking (whereas `baselines/vanilla.py:59-66` adds Gumbel noise *before* applying the `-1e9` mask).
2. **Redundant Actor Forward Passes for Regularization (`lines 300-312, 345-348`):**
   - When `actor_output_regularization > 0` or `pre_tanh_reg > 0`, `_actor_output_regularization()` and `pre_tanh_penalty()` re-execute the full actor encoder independently of `_policy_outputs()` / `_actor_action()`, doubling actor compute and autograd memory.
3. **Critic Loss Scale & Coupled Global Gradient Clipping (`lines 271-281`):**
   - With `share_critic_parameters=False`, all $N=6$ independent critics share a single `self.critic_optimizer` (`line 79`). `loss` is scaled by `len(self.critics)` (`line 278`) to undo `F.mse_loss`'s average over the agent axis, **but** `grad_clip_mode="global"` (`schema.py:26`, `grad_clip_norm=10.0`) clips the joint norm of all 6 critics together—so a TD spike on UAV 0 clips the gradients of UAVs 1–5.
   - Additionally, `sync_critic_loss_scale=False` (default) uses `l1 + l2` (`line 274`), whereas `masac/learner.py:299` uses `0.5 * (l1 + l2)`, creating an uncompensated $2\times$ effective critic gradient scale discrepancy between MATD3 and MASAC.
4. **Inconsistent Critic Target Update Skip (`lines 467-471`):**
   - `update_targets()` is only executed if `self.actor_updates != actor_before`. If an actor update skips due to all-dead batch (`line 319`) or FP16 overflow (`line 398`), `target_critics` are also skipped even though `critics` updated.

### 2.2 `uav_network/algorithms/masac/learner.py`

1. **$N \times K$ Exhaustive Critic Enumeration Bottleneck (`lines 159-241`):**
   - `_expected_q_shared_all_full` (`lines 224-241`) and `_expected_q_all_full` (`lines 178-192`) enumerate all $K$ discrete destinations for each of the $N$ agents, forming tensors of shape `(N, B, K, N, A)`. For $N=6, B=2048, K=8$, each critic target and actor update evaluates **$98,304$ critic inputs** (and backpropagates through $98,304$ in `update_actor`).
   - While `shared_critic_mode="split"` (`lines 236-238`, using `TwinCritic.forward_shared_state` in `core/models.py:160-199`) avoids duplicating the first-layer state projection $W_s s$, hidden layers 2 and 3 still execute on all $N \cdot B \cdot K$ rows.
2. **Redundant Actor Sampling in `update_actor` (`lines 337, 348-355`):**
   - Line 337 calls `base_joint, *_ = self._joint_sample(data["observation"])` under `no_grad()`, and then lines 348–355 immediately re-sample `continuous_actions` from `self.actors` with gradients enabled. That doubles actor forward passes on every update.
3. **Redundant `entropy_bonus` Computation in Independent-Critic Loop (`lines 278-288`):**
   - When `share_critic_parameters=False`, lines 284–285 recompute the exact same team `entropy_bonus` tensor $N=6$ times inside the `for i, critic in enumerate(self.target_critics)` loop.
4. **Diluted Discrete Entropy Target & Dual Gradient (`lines 385-393, 419-424`):**
   - When `mask_aware_discrete_entropy_target=True` (default in `schema.py:39`), `choices = valid_destinations(obs, self.destinations).sum(-1).float()` (`line 386`). For active UAVs with only 1 valid option (`SILENT`, `choices == 1`), `choices.log() == 0` and discrete entropy $H_d = 0$, yet those states are included in the denominator `count = active.sum()` (`lines 377, 382, 387`).
   - If 90% of active transitions have only 1 valid destination, both `hd` and `td` are diluted by $0.1\times$, shrinking the `alpha_d` gradient by $10\times$ compared to masking strictly over `valid_counts > 1` (as done in `vanilla_masac.py:182-183`).
5. **Unconditional `update_targets()` (`lines 469-470`):**
   - `self.update_targets()` runs even if `update_actor` returned early (`line 328-329`) or failed FP16 scaling (`line 410-411`).
6. **Skewed Telemetry on Dead Agents (`lines 454-456`):**
   - `continuous_entropy`, `discrete_entropy`, and `target_continuous_entropy` average over all $N$ agents unconditionally (`hc.mean()`, `hd.mean()`, `tc.mean()`), including fully dead agents whose entries are `0.0`.
7. **Fragile `probs == 0` Zeroing (`line 97`):**
   - `logs = logs.masked_fill(probs == 0, 0)` relies on `exp(-3.4e38) == 0` instead of explicitly masking with `~mask`.

### 2.3 `uav_network/algorithms/baselines/vanilla.py` (`VanillaMATD3` & `GPUHybridReplayBuffer`)

1. **Zero Alive-Masking (`lines 298-360`):**
   - `VanillaMATD3` never checks `obs[..., 9] > 0.5`. Dead UAVs receive non-zero continuous actions + exploration noise in `act()` (`line 303`), non-zero target actions + target noise in `update()` (`lines 319-323`), and full unmasked actor gradients (`lines 341-343`).
2. **Termination vs. Truncation Bug (`lines 101, 115, 186, 327`):**
   - `GPUHybridReplayBuffer` stores `dones` (not `terminated`) and `VanillaMATD3.update()` computes `target_q = rewards + self.gamma * (1.0 - dones) * torch.minimum(tq1, tq2)`. Any time-limit truncation (`truncated=True, terminated=False`) erroneously zeroes future return bootstrapping.
3. **Simultaneous All-Agent Actor Substitution vs. BenchMARL/Ackermann Counterfactual Substitution (`lines 341-343`):**
   - `actor_loss_t = -self.critic.q1_only(state, pred_cont, pred_disc).mean()` replaces *all* $N$ agents' actions simultaneously with current policy outputs rather than holding peers at replay actions $a_{-i}^{\text{replay}}$ (Lowe 2017 Eq. 5; Ackermann 2019 Alg. 1; BenchMARL `Maddpg`). While valid as a cooperative shared-parameter variant, it is mathematically distinct from `matd3/learner.py` and `HybridMATD3V344` and must be explicitly distinguished in comparisons.
4. **FP16 Replay Quantization (`lines 94-97, 128-131`):**
   - `obs`, `next_obs`, `state`, `next_state` are downcast to `torch.float16`, introducing quantization error (~$10^{-3}$ relative precision) into physical positions, velocities, battery SOC, and RF telemetry.
5. **Missing XY Disk Projection & Neighbor82 Power Control:**
   - `act()` and `update()` clip continuous actions to $[-1, 1]^2$ without projecting onto the unit disk $\|a_{xy}\|_2 \le 1$, and have no power-cap affine compression or fixed-radio head handling.

### 2.4 `uav_network/algorithms/baselines/vanilla_masac.py` (`VanillaMASAC`)

1. **Zero Alive-Masking (`lines 131-199`):**
   - Dead UAVs are never masked out of `act()`, `_joint_entropy_term_v382()` (`lines 151, 167`), `actor_loss` (`line 168`), or `alpha_c_loss` (`line 181`). Dead UAVs' sampled continuous log-probs actively corrupt `log_alpha_c` and inflate the soft Bellman entropy bonus!
2. **Termination vs. Truncation Bug (`lines 142, 152`):**
   - Uses `1.0 - dones` instead of `1.0 - terminated`.
3. **Biased ST-Gumbel-Softmax Discrete Critic Gradient (`lines 73, 164-168`):**
   - Evaluates `Q(s, p_cont, p_disc)` at a single ST-Gumbel-Softmax sample while using exact Shannon entropy `ent_d` in the actor and target losses. Note: the `alpha_c_loss` and `alpha_d_loss` signs (`lines 181, 183`) are mathematically **correct** (both increase `log_alpha` when entropy falls below target), and `multi_opt = (valid_counts > 1.0)` (`line 182`) correctly excludes single-option states from `alpha_d_loss`.
4. **Subtle Gradient Issue in `entropy_disc` (`lines 75-76`):**
   - `entropy_disc = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)` computes `log(clamp_min(probs, 1e-8))` instead of `F.log_softmax(masked_logits)` with `masked_fill(~mask, 0.0)`.
5. **Inconsistent Critic Loss Factor & Alpha Bounds:**
   - `critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)` (`line 155`) is $2\times$ larger than `masac/learner.py:299` (`0.5 * (mse1 + mse2)`). `LOG_ALPHA_MAX = 2.0` (`vanilla.py:28`) vs `5.0` (`masac/learner.py:254`).

### 2.5 `uav_network/algorithms/baselines/benchmarl_matd3_reference.py` (`BenchMARLMATD3Reference`)

1. **Unmasked Actor Loss & Pre-Tanh Regularization on Dead UAVs (`lines 176-187`):**
   - Although `own_action` is zeroed for dead UAVs (`line 176`), `actor_loss = -q1(q_input).mean()` (`line 180`) averages over dead rows, and `self.actor_pre_tanh_regularization * z.square().mean()` (`line 182`, default `1e-3`) applies **unmasked L2 penalty on dead UAVs' pre-tanh logits**, causing Adam to update dead agents' weights even when `active.sum() == 0`.
2. **Missing XY Disk Projection (`lines 86-90, 134-138, 176`):**
   - Outputs raw `tanh(z)` in $[-1, 1]^2$ without unit-disk projection.
3. **Rigid Hardcoded ABI (`lines 33, 45-49`):**
   - Hardcoded to `N=6`, `obs_dim=95`, `state_dim=570`, `act_dim=2`, fixed event-driven comm (`event_driven_comm_action_torch`), incompatible with Neighbor82 learned routing/power.

### 2.6 `uav_network/algorithms/baselines/hybrid_matd3_v344.py` (`HybridMATD3V344`)

1. **Global RNG Side Effect (`line 93`):**
   - `torch.manual_seed(seed)` in `__init__` mutates global PyTorch RNG state.
2. **Gumbel-Softmax Masking Order (`lines 290-291`):**
   - Masks logits with `-1e9` *before* `F.gumbel_softmax(...)`, adding Gumbel noise to masked entries (safer to mask after Gumbel noise as in `vanilla.py:59-66`).
3. **Hardcoded Constants & Non-Configurable Hyperparameters (`lines 19-21, 90-91, 101-102, 266, 310, 316`):**
   - `N=6`, `D=8`, `CONT=4`, `gamma=0.99`, `tau=0.005`, `lr=3e-4`, `grad_clip=10.0`, `reg=0.001` are hardcoded; critic always concatenates local observations `o` (`line 186`) and cannot accept separate privileged `state`.
4. **Positive Design Patterns Worth Preserving:**
   - `_project_executed_xy()` (`lines 118-128`) and `_policy_to_executed_cont()` (`lines 130-145`) properly align critic inputs with Warp's unit-disk physics and differentiable RF power caps.
   - `_mask_inactive_cont()` (`lines 148-151`) properly sets dead UAVs to `(0, 0)` motion and `-1.0` ($P_{\min}$) for **all** RF power dimensions (`continuous[..., 2:]`).
   - Inactive-aware `active_weight` masking on both `policy_q` and `reg` (`lines 296-310`) is mathematically sound (unlike `BenchMARLMATD3Reference`).

### 2.7 `uav_network/algorithms/baselines/canonical_continuous.py` (`CanonicalContinuousMATD3` & `CanonicalContinuousMASAC`)

1. **Missing Peer Entropy in `CanonicalContinuousMASAC` Soft Bellman Target (`line 413`):**
   - `y = rew + self.gamma * (1.0 - term) * (tq - alpha[i] * next_logps[i])` uses shared team reward `rew` (`line 394`) but subtracts only agent $i$'s entropy instead of $\sum_{j=1}^N m'_j \alpha_j \log \pi_j(a'_j|o'_j)$, under-weighting team entropy by $N=6$.
2. **Off-Policy Replay Peer Actions in `CanonicalContinuousMASAC` Actor Update (`lines 436-439`):**
   - `joint_i = act_cont.clone(); joint_i[:, i] = a_i * alive[:, None]` evaluates $Q(s, a_{-i}^{\text{replay}}, \pi_i(o_i))$ using **stale replay peer actions** instead of current policy peer actions (unlike `masac/learner.py:337` and BenchMARL `Masac`).
3. **Unclamped `log_alpha` (`lines 304, 451-458`):**
   - `self.log_alpha` is never clamped; combined with `LOG_STD_MIN = -20.0` (`line 362`), entropy collapse can drive `log_alpha.exp()` to `inf` or `0.0`.
4. **Missing `try...finally` Around `requires_grad_(False)` (`lines 251-261, 433-447`):**
   - Any exception during actor backward leaves critic parameters permanently frozen (`requires_grad=False`).
5. **Missing XY Disk Projection (`lines 189-193, 216-220, 366-378`):**
   - Critic sees unprojected $[-1, 1]^2$ square actions.
6. **Hardcoded `compact_3` Comm Trigger (`lines 27-59`):**
   - `event_driven_comm_action_np/torch` hardcodes `obs[..., -3:]`, `obs[..., 9]`, `obs[..., 10]`; incompatible with `per_peer` (7/8 destinations) and Neighbor82.

---

## 3. Core Infrastructure, Precision & Replay Audit

| Module | Exact Lines | Findings |
|---|---|---|
| `core/action_utils.py` | `6-11, 21-38` | (1) Hardcoded magic index `observation[..., 9] > .5` for alive flag; (2) `canonical_continuous()` assumes only `continuous[..., -1:]` is RF power—**broken for Neighbor82 4D/5D** (`[ax, ay, p_hello, p_data, (p_ack)]`); (3) `joint_action()` similarly zeroes only `[..., -1:]`; (4) `masked_log_probabilities()` fills with `finfo.min = -3.4e38`, requiring fragile downstream `probs == 0` patching. |
| `core/models.py` | `10, 139, 160-199` | (1) `LOG_STD_MIN = -20` allows $\sigma = 2\times 10^{-9}$ and extreme `log_prob` spikes; (2) `DeterministicActor.forward()` returns `probs` instead of `logits`, forcing double `log(exp(...))`; (3) `TwinCritic.forward_shared_state()` is a clean first-layer $W_s s + W_a a + b$ optimization worth keeping for counterfactual MATD3 / exact-discrete MASAC. |
| `core/parallel_critics.py` | `15-26` | Re-stacks all $N$ critics' parameter tensors (`torch.stack`) on **every forward call** before `torch.vmap(functional_call)`. Natively batched 3D parameters `(N, out, in)` with `torch.bmm` eliminate per-call stacking overhead. |
| `core/masked_adam_v383.py` | `20-49` | Pure-Python non-fused optimizer; **blocking `bool(mask.any())` host sync** per parameter tensor per step (`line 30`); casts step counter to **`torch.float64`** (`line 44`), hitting 1/32th FP64 throughput on Tesla T4 GPUs. |
| `core/precision.py` | `87, 95, 128, 142, 152-187` | Two blocking `torch.isfinite().all()` host syncs per FP16 step (`lines 128, 142`); `cache_enabled=False` (`line 95`); `bf16` unsupported natively on Tesla T4 (`sm_75`). Standard FP32 baselines should bypass `MixedPrecision` entirely. |
| `core/optimization.py` | `47-67, 71, 81-97, 107-118` | (1) `step_optimizer` (`line 71`) and `step_actor_optimizers` (`lines 107, 115`) trigger **blocking `torch.isfinite` host syncs on EVERY update**; (2) `gradient_norm_and_clip` computes **double full-gradient norm reductions** (`lines 49-50` + `line 59`) unless `UAV_FAST_GRAD_CLIP=1`; (3) `scalar_metrics` (`lines 96-97`) executes **15–30 individual `.cpu()`/`.item()` syncs** unless `UAV_BATCH_SCALAR_METRICS=1`; (4) `compile_models()` (`lines 127-132`) compiles only `critic_values` and `actor.encoder`, leaving outer loops uncompiled. |
| `core/replay.py` | `13-40, 58-100` | (1) `ReplayBuffer` is CPU NumPy, single-item `add()`, slow `rng.choice(..., replace=False)`; (2) `TensorReplayBuffer.add_batch()` (`lines 85-88`) uses scatter fancy-indexing `self.data[name][indices] = tensor` instead of contiguous slice copy, and stores redundant `obs` + `next_obs` + `state` + `next_state` in full FP32 (up to 4× VRAM). |
| `core/one_hop_replay_v383.py` | `8-47` | **Hardcoded CPU-only storage** (`device='cpu'`, `line 15`), copies GPU→CPU on every `add_batch` (`line 27`), runs **6 blocking `torch.isfinite` checks** (`line 29`), and samples on CPU via `rng.choice(..., replace=False)` (`line 46`) without pinned memory. |

---

## 4. GPU Performance Bottleneck Audit (Per-Update Cost Comparison)

| Implementation | Actor/Critic Forward Structure | Optimizers | Soft Update | Blocking GPU→CPU Syncs / Update | Replay Storage |
|---|---|---|---|---|---|
| `matd3/learner.py` (default cfg) | 6× Python loops (`share=False, vec=False`) | 7 non-fused `Adam` (`fused=False`) | Python `lerp_` loop | **~25–40** (`active.any`, 6× `eligible[i]`, `isfinite`, 15+ `scalar_metrics`, gradient probes) | CPU/CUDA `TensorReplayBuffer` (scatter write) |
| `masac/learner.py` (default cfg) | 6× Python loops + $N\cdot B\cdot K$ enumeration | 7 non-fused `Adam` + Python `MaskedAdamV383` (FP64!) | Python `lerp_` loop | **~30–45** (`active_mask.any`, 6× `eligible`, `nonzero` in `valid_routes`, `MaskedAdamV383`, `isfinite`, `scalar_metrics`) | CPU/CUDA `TensorReplayBuffer` |
| `baselines/hybrid_matd3_v344.py` | 4× (6× Python loops) + extra telemetry forward | **12 non-fused `Adam`** | Python `lerp_` loop | **~70+** (~28 in `_validated`, 12 `isfinite`, 12 `clip_grad_norm_`, 12 `float()`, 6 `any()`, 5 telemetry) | CPU-only `JointTensorReplayV383` |
| `baselines/benchmarl_matd3_reference.py` | 4× (6× Python loops) + extra telemetry forward | **12 non-fused `Adam`** | Python `mul_/add_` loop | **~17+** (3 in `_validated`, 14 `float()`) | External |
| `baselines/canonical_continuous.py` | 4× (6× Python loops) | **12 non-fused `Adam`** (+ `MaskedAdamV383`) | Python `mul_/add_` loop | **~15–20+** (`bool(alive.any())`, 12 `item()`, `MaskedAdamV383`) | External |
| `baselines/vanilla.py` / `vanilla_masac.py` | Batched `(B, N, ...)` shared actor/critic | 2–3 **fused `Adam`** (`fused=True`) | **`torch._foreach_lerp_`** | **12 in `add_batch`** + 3–5 `.item()` in `update()` | GPU **FP16** `GPUHybridReplayBuffer` |
| **Target Canonical FP32 Blueprint** | **Batched shared OR `bmm` ensemble** | **2–3 fused `Adam`** (`fused=True`) | **`torch._foreach_mul_/add_`** | **0** in hot loop (batched D2H every $K_{\text{log}}$ steps) | **GPU FP32** ring buffer (contiguous slice copy, zero `obs`/`state` duplication) |

---

## 5. Canonical, Clean, Standard FP32 Blueprint (`MATD3` & `MASAC`)

To ensure scientifically fair, publication-grade comparisons aligned with **BenchMARL**, **FastTD3**, and **FlashSAC**, both baselines should share one clean FP32 foundation (`ActionSpec`, `FlashFP32ReplayBuffer`, zero-sync execution) and differ **strictly** in their canonical algorithm equations.

### 5.1 Shared Contract: Action Space, Alive Masking & Termination

1. **`ActionSpec` (Unifies Pure-Continuous 2D & Neighbor82 Hybrid 4D/5D + 8-Way Routing):**
   - `num_agents: int` ($N=6$), `motion_dim: int = 2`, `power_dim: int` ($\in \{0, 1, 2, 3\}$), `disc_dim: int` ($\in \{0, 3, 7, 8\}$), `alive_obs_index: int = 9`.
   - **Differentiable Physics Alignment (used identically in `act`, `target_actions`, `actor_update`):**
     - Motion XY: $a_{xy} = \tilde{a}_{xy} / \max(1, \|\tilde{a}_{xy}\|_2)$ (unit disk matching Warp physics).
     - Learned RF powers ($p \in [-1, 1]^{\text{power\_dim}}$): affine cap compression $p_{\text{exec}} = -1 + (p + 1) \cdot \frac{P_{\max} - P_{\min}}{0.5 - P_{\min}}$; fixed-power dims injected as constants without noise/gradients.
     - Dead-agent canonicalization ($m_i = \mathbb{I}[\text{obs}_{i, \text{alive}} > 0.5]$):
       $$a_{i,xy} \leftarrow m_i \cdot a_{i,xy}, \quad a_{i,\text{power}} \leftarrow \text{where}(m_i, a_{i,\text{power}}, -1), \quad a_{i,\text{disc}} \leftarrow \text{where}(m_i, a_{i,\text{disc}}, e_{\text{SILENT}})$$
   - **Discrete Masking (FP32):** Always apply `mask = valid_mask & alive[..., None]; mask[..., 0] = True` (`SILENT` fallback). For ST-Gumbel-Softmax, add Gumbel noise **before** masking with `-1e9` in FP32.
2. **Strict Termination vs. Truncation:**
   - Replay stores `terminated` (true failure/mission end, `float32` $\in \{0, 1\}$), **never** `done = terminated | truncated`.
   - Bellman bootstrap factor is strictly $\gamma (1 - d_{\text{term}})$.

### 5.2 Shared GPU-Native FP32 Replay (`FlashFP32ReplayBuffer`)

- **Precision:** Strictly `torch.float32` for `obs`, `act_cont`, `act_disc`, `reward`, `terminated`; `torch.bool` for `mask` (zero FP16 quantization).
- **Zero-Duplication VRAM Layout (FastTD3 `playground_mode` + Ring Deduplication):**
  - When `state = obs.flatten(1)` (standard CTDE without extra privileged state), do **not** store `state`/`next_state` separately—derive `state = obs.reshape(B, -1)` on sample (cuts VRAM in half!).
  - Store transitions in `(num_envs, T_per_env, ...)` ring tensors on `cuda:0` with contiguous slice writes `buf[:, ptr] = batch` (zero scatter indexing, zero `torch.isfinite` host syncs).
  - Deduplicate `next_obs`: when `reset[e, t] == False`, `next_obs[e, t] = obs[e, (t + 1) % T]`; store `terminal_next_obs` only on episode resets (or store `(capacity, ...)` flat FlashSAC buffer if `obs` + `next_obs` fits in VRAM: at 1M steps, $N=6, O=95$, `obs + next_obs` without duplicated `state` is `4.56 GiB` FP32; with ring deduplication it is **~2.4 GiB FP32**—easily fitting on a single 16 GiB T4 alongside networks and Warp).

### 5.3 Canonical FP32 `MATD3` (TD3 Extension of BenchMARL `MADDPG`)

- **Architecture (Plain FP32 MLP, no BN/LN):**
  - **Shared mode (recommended cooperative default):** 1 Actor `MLP(obs_dim + N -> 256 -> 256 -> [cont_dim, disc_dim])` (ReLU, default init) evaluated in one `(B*N, ...)` pass; 1 Twin Critic `Q1, Q2: MLP(state_dim + N*(cont_dim + disc_dim) -> 256 -> 256 -> 1)`.
  - **Independent mode (BenchMARL `share_param=False`):** Batched `EnsembleLinear(N, in, out)` using `torch.bmm` (1 fused kernel instead of 6× Python loops) with a single `Adam(..., fused=True)` optimizer.
- **Critic Update (every step):**
  1. Target action (no grad):
     - Continuous: $\tilde{a}'_{i,\text{cont}} = \text{Canon}\big(\text{Proj}_{\text{disk}}(\text{clip}(\mu_{\theta'_i}(o'_i) + \text{clip}(\epsilon, -0.5, 0.5), -1, 1))\big)$, $\epsilon \sim \mathcal{N}(0, 0.2^2)$.
     - Discrete (`disc_dim > 0`): **deterministic masked argmax** $\tilde{a}'_{i,\text{disc}} = \text{one\_hot}(\arg\max_{d \in \mathcal{M}(o'_i)} \ell_{\theta'_i}(o'_i)_d)$ (no Gumbel noise in target!).
  2. Clipped double-Q target:
     $$y = r + \gamma (1 - d_{\text{term}}) \min_{j=1,2} Q_{\phi'_j}(s', \tilde{\mathbf{a}}')$$
  3. Loss: $\mathcal{L}_Q = \text{MSE}(Q_{\phi_1}(s, \mathbf{a}), y) + \text{MSE}(Q_{\phi_2}(s, \mathbf{a}), y)$ (pure MSE, `grad_clip_norm = 0.5` or `10.0` matched identically with MASAC).
- **Delayed Actor & Target Update (every `policy_delay = 2` critic steps):**
  1. Freeze critic: `critic.requires_grad_(False)` (inside `try...finally`).
  2. Forward actor on `obs`: continuous `mu_cont` (with disk projection + power cap + alive mask); discrete `pred_disc = masked_st_gumbel_softmax(logits, mask, tau=1.0)` (mask applied *after* Gumbel noise, dead agents forced to `SILENT`).
  3. **Counterfactual Per-Agent Q1 (strict BenchMARL/Ackermann MATD3 default):** Construct `(N, B, N, A)` where row $i$ replaces only agent $i$'s action with $\hat{a}_i$ while keeping peers at `replay_actions.detach()`, and evaluate $Q_{\phi_1}$ in **one** batched pass using `TwinCritic.forward_shared_state(..., q1_only=True)` (reusing $W_s s$). *(Optional flag `cooperative_joint_actor_grad=True` enables 1-pass simultaneous substitution for ablations.)*
  4. Zero-sync alive-masked actor loss:
     $$\mathcal{L}_\mu = -\frac{\sum_{b=1}^{B} \sum_{i=1}^{N} m_{b,i} \, Q_{\phi_1}(s_b, \mathbf{a}_{b,-i}^{\text{replay}}, \hat{a}_{b,i})}{\max\big(1, \sum_{b,i} m_{b,i}\big)}$$
     *(Note: when $\sum m_{b,i} = 0$, numerator is `0` with zero grad; no `bool(alive.any())` sync needed!)*
  5. Polyak update (`tau = 0.005`) for both `target_actor` and `target_critic` via `torch._foreach_mul_(tgt, 1.0 - tau)` + `torch._foreach_add_(tgt, src, alpha=tau)`.

### 5.4 Canonical FP32 `MASAC` (BenchMARL `MASAC` + FlashSAC GPU Efficiency)

- **Architecture (Plain FP32 MLP, no BN/LN):**
  - Same shared or `bmm`-batched independent MLP `[256, 256]` ReLU topology as `MATD3` for exact parameter-count parity.
  - Continuous head: `TanhNormal` with `log_std` clamped to **`[-5.0, 2.0]`** in FP32, exact stable Jacobian $\log \pi_c(a|o) = \log \mathcal{N}(u; \mu, \sigma) - 2(\ln 2 - u - \text{softplus}(-2u))$, masked by `alive` ($m_i$).
  - Discrete head (`disc_dim > 0`): masked raw logits (`-1e9`), exact `log_probs = F.log_softmax(masked_logits, dim=-1)`, `probs = log_probs.exp()`, exact Shannon entropy $\mathcal{H}_d(o_i) = -\sum_k \mathbb{I}[\text{mask}_{i,k}] \, p_{i,k} \log p_{i,k}$ (zeroing masked entries via `~mask`, never `probs == 0`).
- **Critic Update (every step):**
  1. Sample next joint actions $\mathbf{a}' \sim \pi_\theta(\cdot | \mathbf{o}')$ (with disk projection, power cap, and alive canonicalization).
  2. Alive-masked joint team entropy bonus (consistent with team-reward $Q_{\text{team}}$):
     $$\mathcal{E}(\mathbf{o}', \mathbf{a}') = \sum_{i=1}^{N} m'_i \Big(\alpha_c \log \pi_c(a'_{i,c} | o'_i) - \alpha_d \mathcal{H}_d(\pi_d(\cdot | o'_i))\Big)$$
  3. Soft Bellman target:
     $$y = r + \gamma (1 - d_{\text{term}}) \Big(\min_{j=1,2} Q_{\phi'_j}(s', \mathbf{a}') - \mathcal{E}(\mathbf{o}', \mathbf{a}')\Big)$$
  4. Critic loss: $\mathcal{L}_Q = \text{MSE}(Q_{\phi_1}(s, \mathbf{a}), y) + \text{MSE}(Q_{\phi_2}(s, \mathbf{a}), y)$ (exact same factor as `MATD3` for fair LR comparison).
- **Actor Update (every step, critic `requires_grad_(False)`):**
  - **Fast FlashSAC Mode (`discrete_grad_mode="st_gumbel"`, 1 critic pass):** Sample $\mathbf{a} = (\mathbf{a}_c, \mathbf{a}_d^{\text{ST-Gumbel}}) \sim \pi_\theta(\cdot|\mathbf{o})$, compute $Q_\pi = \min(Q_{\phi_1}(s, \mathbf{a}), Q_{\phi_2}(s, \mathbf{a}))$, and minimize:
    $$\mathcal{L}_\pi = \frac{1}{B} \sum_{b=1}^{B} \Big(\mathcal{E}(\mathbf{o}_b, \mathbf{a}_b) - Q_\pi(s_b, \mathbf{a}_b)\Big)$$
  - **Exact Hybrid-SAC Mode (`discrete_grad_mode="exact"`, zero ST bias):** Reuse `TwinCritic.forward_shared_state` to compute exact $\sum_k \pi_d(k|o_i)[\alpha_d \log \pi_d(k|o_i) - \min_j Q_{\phi_j}(s, \mathbf{a}_{-i}^{\text{curr}}, (a_{i,c}, e_k))]$ masked by $m_{b,i}$ (eliminating the redundant second actor sample present in `masac/learner.py:337,348`).
- **Dual Temperature Update (Standard Fused Adam, Zero `MaskedAdamV383`):**
  - Scalar `log_alpha_c`, `log_alpha_d` (shared mode) or `(N,)` vector (independent mode), clamped to `[-10.0, 2.0]` (or `[-10.0, 5.0]` configurable).
  - Continuous target $\bar{\mathcal{H}}_c = -d_{\text{cont,learned}}$, masked strictly over `alive`:
    $$\mathcal{L}_{\alpha_c} = -\frac{\sum_{b,i} m_{b,i} \, \log\alpha_c \, (\text{sg}[\log \pi_c(a_{b,i,c}|o_{b,i})] + \bar{\mathcal{H}}_c)}{\max(1, \sum_{b,i} m_{b,i})}$$
  - Discrete target $\bar{\mathcal{H}}_d(o_{b,i}) = \rho \ln |\mathcal{M}(o_{b,i})|$, masked strictly over `multi_opt = alive & (valid_count > 1)`:
    $$\mathcal{L}_{\alpha_d} = -\frac{\sum_{b,i} \mathbb{I}[\text{multi\_opt}_{b,i}] \, \log\alpha_d \, (\bar{\mathcal{H}}_d(o_{b,i}) - \text{sg}[\mathcal{H}_d(o_{b,i})])}{\max(1, \sum_{b,i} \mathbb{I}[\text{multi\_opt}_{b,i}])}$$
- **Target Polyak Update (every step):** `torch._foreach_mul_` + `torch._foreach_add_` on `target_critic`.

### 5.5 FlashSAC / FastTD3 Zero-Sync Execution Checklist

1. `torch.optim.Adam(..., fused=True)` on CUDA for actor, critic, and alpha.
2. `optimizer.zero_grad(set_to_none=True)` everywhere.
3. Zero `.item()`, `bool()`, `torch.isfinite().all()`, or `.nonzero()` inside `add_batch()` or `update()`.
4. Keep metrics as 0-D CUDA tensors inside `update()`; perform a single `torch.stack(metrics).cpu().tolist()` only on logging steps (e.g., every 100–500 updates).
5. Wrap the entire `update_step()` function with `torch.compile(update_step, mode="reduce-overhead")` and call `torch.compiler.cudagraph_mark_step_begin()` per step.
6. Run vectorized GPU evaluation (`num_eval_envs` in parallel, zero `.item()` in episode loop) and on Kaggle 2× T4 run independent parallel seeds (1 seed per GPU) or GPU0=train / GPU1=async-eval to avoid PCIe Gen3 AllReduce overhead.
