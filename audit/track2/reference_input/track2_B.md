# Track 2B — Independent MARL Algorithm Audit & Canonical FP32 MATD3/MASAC Specification

**Auditor**: Agent 2B (Independent MARL Algorithm Auditor)  
**Target Codebase**: `/working_dir/c_1576c711e877ab7e/work_v394_v2`  
**References**: BenchMARL (`Maddpg` / `Masac`), TD3 (Fujimoto et al., 2018), MATD3 (Ackermann et al., 2019), SAC v2 (Haarnoja et al., 2019), FastTD3 (arXiv:2505.22642), FlashSAC (arXiv:2604.04539)

---

## 1. Executive Summary

The repository currently contains **six** overlapping MARL learner implementations across four modules (`matd3/learner.py`, `masac/learner.py`, `baselines/hybrid_matd3_v344.py`, `baselines/vanilla.py`, `baselines/vanilla_masac.py`, `baselines/benchmarl_matd3_reference.py`, and `baselines/canonical_continuous.py`), **none** of which simultaneously satisfies:
1. Canonical FP32 BenchMARL-aligned MATD3 / MASAC semantics,
2. Exact Neighbor82 action/observation/masking ABI (`N=6`, `D=8`, `cont_dim ∈ {4, 5}` with configurable fixed-radio subsets, unit-disk XY projection, active/retired UAV masking),
3. Support for both shared-parameter and independent-parameter CTDE, and
4. Zero-sync, high-throughput GPU execution (FastTD3 / FlashSAC standards).

The active trainer (`scripts/gpu/train_one_hop_power_v365.py`) is currently coupled to `HybridMATD3V344` + CPU-resident `JointTensorReplayV383` + CPU-default Warp, incurring **>70 blocking CUDA-to-CPU synchronizations per `update()` call**, sequential per-agent Python loops, unfused Adam, and full CPU↔GPU replay round-trips. Meanwhile, the newer GPU-oriented `VanillaMATD3` / `VanillaMASAC` baselines omit dead-UAV masking (corrupting both Q-targets and SAC entropy/alpha), omit XY disk projection, quantize observations/states to FP16 while duplicating `state = obs.flatten(1)` (4× VRAM waste), use `dones` instead of `terminated`, and cannot run independent-parameter CTDE.

---

## 2. File-by-File Algorithmic, Gradient/Masking, and GPU Audit

### 2.1 `uav_network/algorithms/matd3/learner.py` (Legacy Hybrid MATD3)

| Severity | Category | File:Line Evidence | Finding & Impact |
|---|---|---|---|
| **Critical** | Physics / ABI Mismatch | `matd3/learner.py:115, 142, 164, 172, 190, 200`; `core/models.py:136-139`; `core/action_utils.py:21-31` | **Missing XY unit-disk projection**: `DeterministicActor.forward` outputs `raw.tanh() ∈ [-1,1]^2` (a square), and `canonical_continuous` never projects `(ax, ay)` onto the unit disk `xy / max(1, ||xy||)`. Warp executes disk-projected acceleration (`hybrid_matd3_v344.py:118-128`), creating a systematic actor/critic vs. physics mismatch in the corners of $[-1,1]^2$. |
| **Critical** | Neighbor82 ABI | `matd3/learner.py:39`; `configuration/schema.py:92`; `core/action_utils.py:28-31` | **Incompatible with Neighbor82**: `destinations = n + 1 = 7` (Neighbor82 requires `D = 8`: `0=SILENT, 1..6=UAV0..5, 7=GCS`; `one_hop_world_v365.py:70-73`). `schema.py:92` restricts `continuous_dim ∈ {2, 3}` (Neighbor82 needs `4` or `5`). `canonical_continuous` only treats `continuous[..., -1:]` as power instead of `continuous[..., 2:]`. |
| **High** | Gradient / Numerical | `matd3/learner.py:100-107`; `core/models.py:139` | **Lossy `logits → log_softmax → exp → clamp_min(1e-12) → log → gumbel_softmax` pipeline**: Any valid action with `prob < 1e-12` has its gradient zeroed by `clamp_min`; any underflowed `prob == 0` is permanently masked to `-1e9`. Furthermore, `F.gumbel_softmax` adds Gumbel noise *after* `-1e9` masking rather than masking after noise addition. |
| **High** | Divergence from TD3 | `matd3/learner.py:160, 169` | **Stochastic Gumbel sampling in Bellman targets**: `target_actions()` calls `_relaxed_destination(probs)` (`F.gumbel_softmax(..., tau=1.0, hard=True)`) instead of deterministic masked `argmax`, injecting high categorical variance into Bellman targets (diverging from TD3 target smoothing and from `hybrid_matd3_v344.py:243` / `vanilla.py:325`). |
| **Medium** | Gradient Clipping | `matd3/learner.py:79, 271-281` | **Cross-critic clip dilution**: All `N` independent critics share a single `self.critic_optimizer`. Global `clip_grad_norm_(self.critics.parameters(), clip)` clips the combined $\ell_2$ norm across all `N` critics, shrinking each critic's effective clip threshold by $1/\sqrt{N}$ relative to per-critic optimizers. |
| **Medium** | Redundant Compute | `matd3/learner.py:345-348, 351-358, 417` | **Up to 4× redundant actor encoder forward passes**: `_actor_output_regularization`, `pre_tanh_penalty` (Python loop over `N`), `candidate_actions`, and `_actor_output_diagnostics` each re-run the actor encoder on `data["observation"]`. |
| **High** | GPU Sync / Perf | `matd3/learner.py:319, 392, 438-440`; `core/optimization.py:49-59, 71, 96-97, 107, 115` | **Blocking host syncs & unfused loops**: `bool(active.any())` (L319), `N` × `bool(eligible[i])` (L392), `torch.isfinite(loss)` / `torch.isfinite(norms)` checks in `optimization.py`, duplicate norm calculation in `gradient_norm_and_clip` (unless `UAV_FAST_GRAD_CLIP=1`), per-key `.cpu().item()` in `scalar_metrics` (unless `UAV_BATCH_SCALAR_METRICS=1`), and per-parameter Python `lerp_` loop in `update_targets` (L438-440) instead of `torch._foreach_lerp_`. |

---

### 2.2 `uav_network/algorithms/masac/learner.py` (Legacy Hybrid MASAC)

| Severity | Category | File:Line Evidence | Finding & Impact |
|---|---|---|---|
| **Critical** | Physics / ABI Mismatch | `masac/learner.py:38-40, 99, 126, 137` | Same missing XY disk projection and Neighbor82 ABI incompatibility (`D=7`, `cont_dim ≤ 3`, single-dim power masking) as `matd3/learner.py`. Also calls `canonical_continuous(..., destination=0)` at L99 and again with sampled `destination` at L126/137. |
| **High** | Numerical Stability | `core/models.py:10-11, 80-82` | **`LOG_STD_MIN = -20`**: Allows $\sigma = e^{-20} \approx 2\times 10^{-9}$, causing severe log-prob spikes ($-\log\sigma = +20$ per dim) and Q/alpha instability. CleanRL / BenchMARL / FlashSAC / `vanilla_masac.py:35` clamp `log_std_min = -5.0`. |
| **High** | Alpha Masking Bug | `masac/learner.py:382, 385-387, 419-424, 436` | **Batch-level `available_d` dilutes discrete alpha gradient**: `hd` (L382) and `target_d` (L387) are averaged over *all* `active` rows, including single-option rows (`K_valid == 1`, where $H_d = 0$ and $\ln 1 = 0$). `available_d` (L420-421) is only a per-agent batch-any boolean. If only 1 of 256 rows has `K_valid > 1`, the alpha gradient is diluted by 256× while Adam's step counter still increments. |
| **High** | Algorithmic / Perf | `masac/learner.py:194-206, 224-242, 336-337, 349-364` | **48× critic blowup + double actor sampling**: `_expected_q_shared_all_full` expands `(B, N, K)` into `N*B*K` critic rows (`48*B` for `N=6, K=8`). The sparse `valid_routes` optimization (L198-199) explicitly excludes the online critic (`and critic is not self.critics[0]`), so `update_actor` always pays the full `48*B` backward cost. Additionally, `update_actor` samples all actors twice: once in `_joint_sample` (L337) and again in `_sample_agents` (L350/353). |
| **Medium** | Gradient Clipping | `masac/learner.py:61, 306` | Single `critic_optimizer` over all `N` independent critics dilutes per-critic global gradient clipping by $1/\sqrt{N}$. |
| **High** | GPU Sync / Perf | `masac/learner.py:328, 400, 462-463`; `core/masked_adam_v383.py:30, 42-48` | `bool(active_mask.any())` (L328) + `N` × `bool(active_mask[:, i].any())` (L400) + `MaskedAdamV383.step` `if not bool(mask.any())` (L30) force blocking CUDA syncs. `MaskedAdamV383` runs unfused Python ops with FP64 `pow` (L44-46). `update_targets` uses a Python `lerp_` loop (L462-463). |

---

### 2.3 `uav_network/algorithms/baselines/hybrid_matd3_v344.py` (Active Trainer's Learner)

| Severity | Category | File:Line Evidence | Finding & Impact |
|---|---|---|---|
| **Critical** | GPU Throughput | `hybrid_matd3_v344.py:107-114, 201-228, 261, 266, 268, 280, 311, 316, 318, 328-342` | **>70 blocking CUDA-to-CPU synchronizations per `update()`**: `_as_obs` performs 8 syncs (called 2× in `_validated` = 16 syncs); `_validated` performs ~14 more syncs; critic loop performs 6 × 3 = 18 syncs; actor loop performs 6 × 4 = 24 syncs; saturation metrics perform 4–5 syncs. Completely destroys GPU utilization and makes `torch.compile` / CUDA graphs impossible. |
| **High** | GPU Throughput | `hybrid_matd3_v344.py:94-103, 162, 235, 258, 274, 343-347` | **Sequential `for i in range(6)` Python loops, unfused Adam, per-param Polyak**: 6 separate actor forwards, 12 separate critic forwards/backwards, 12 unfused `Adam` optimizers (`fused=True` not set), and 72 individual `lerp_` kernel launches instead of batched/vectorized ensembles and `torch._foreach_lerp_`. |
| **High** | Masking / Numerical | `hybrid_matd3_v344.py:154-155, 290-291` | **Gumbel noise added *after* `-1e9` mask fill**: `logits = raw.masked_fill(~mask, -1e9)` is passed to `F.gumbel_softmax(logits, tau=1.0, hard=True)`. If Gumbel noise overflows or `tau` is large, masked entries are perturbed; best practice (`vanilla.py:56-65`) masks *after* adding Gumbel noise and dividing by `tau`. |
| **Medium** | Architecture / CTDE | `hybrid_matd3_v344.py:19-21, 90-103, 310` | **Hardcoded topology & non-canonical regularizer**: Hardcoded `N=6, D=8`, `lr=3e-4, gamma=0.99, tau=0.005, policy_delay=2, grad_clip=10.0`, hardcoded `0.001 * reg` pre-tanh penalty (L310; BenchMARL/TD3 default is `0.0`), no `share_actor` / `share_critic` toggle, no separate `state` input (always `obs.flatten(1)`), and not an `nn.Module`. |

---

### 2.4 `uav_network/algorithms/baselines/vanilla.py` & `vanilla_masac.py`

| Severity | Category | File:Line Evidence | Finding & Impact |
|---|---|---|---|
| **Critical** | Masking Bug (Dead UAVs) | `vanilla.py:298-308, 319-325, 341-343`; `vanilla_masac.py:131-135, 149-152, 164-168, 181` | **Complete absence of active-UAV (`obs[..., 9] > 0.5`) masking**: (1) Dead UAVs emit non-zero continuous flight/power actions in `act()`, `target_actions`, and `update_actor`. (2) In `VanillaMASAC`, dead UAVs inject phantom continuous `log_pi_c` into `_joint_entropy_term_v382` for BOTH Bellman targets (L151) and actor loss (L167), and corrupt `alpha_c_loss` (L181). |
| **Critical** | Physics Mismatch | `vanilla.py:248, 303, 323`; `vanilla_masac.py:57, 67` | **Missing XY unit-disk projection** and **missing RF power-cap affine compression / fixed-radio head exclusion** required by Neighbor82. |
| **Critical** | Bootstrapping Bug | `vanilla.py:101, 327`; `vanilla_masac.py:142, 152` | **Uses `dones` instead of `terminated`**: Passing `done = terminated | truncated` wrongly zeroes bootstrap targets on time-limit truncations (violating FlashSAC & Pardo et al. 2018). |
| **High** | Gradient Leakage | `vanilla_masac.py:74-76` | **Unsafe discrete entropy gradient**: `-(probs * torch.log(probs.clamp_min(1e-8))).sum(-1)` has derivative $\log(10^{-8}) = -18.42$ at `probs = 0` instead of `0`, leaking spurious gradients through softmax on masked/near-zero entries. Must use `log_probs = F.log_softmax(masked_logits, dim=-1)` and `torch.where(mask, probs * log_probs, 0.0)`. |
| **High** | Optimizer Drift Bug | `vanilla_masac.py:182-188` | **Stale Adam momentum on `log_alpha_d`**: When `multi_opt.sum() == 0`, `alpha_d_loss = 0` (`grad = 0`), yet `self.alpha_opt.step()` still runs and moves `log_alpha_d` using cached Adam first/second moments. |
| **High** | Precision & VRAM | `vanilla.py:94-103, 123-127, 178-189` | **FP16 quantization + 4× VRAM waste + 12 syncs/insert**: `GPUHybridReplayBuffer` casts `obs`, `next_obs`, `state`, `next_state` to `float16` (violating FP32 canonical requirement and losing precision on small telemetry deltas), duplicates `state = obs.flatten(1)` and `mask = obs[..., -D:]`, stores `act_disc` as FP32 one-hot instead of `uint8` indices, and executes 12 blocking CUDA syncs inside `add_batch()` (L123-127). |
| **Medium** | CTDE & Defaults | `vanilla.py:251-272, 357-359`; `vanilla_masac.py:80-128, 202-208` | Only supports shared-actor + shared-critic (`share_param=True`); cannot run independent-parameter CTDE (`share_param=False`). Defaults `grad_clip_norm = 0.5` (aggressive vs. standard `10.0` / `0.0`). Calls `.item()` 3–5× per update when `return_metrics=True`. Not `nn.Module` subclasses; no `save()`/`load()`. |

---

### 2.5 `uav_network/algorithms/baselines/benchmarl_matd3_reference.py` & `canonical_continuous.py`

| Severity | Category | File:Line Evidence | Finding & Impact |
|---|---|---|---|
| **Critical** | Cooperative MASAC Bug | `canonical_continuous.py:413` | **Missing peer entropy in team-reward Bellman target**: `CanonicalContinuousMASAC` computes `y = rew + gamma * (1 - term) * (tq - alpha[i] * next_logps[i])` using only agent `i`'s entropy for a shared team reward `rew`. For a factorized joint policy $\pi(\mathbf{a}|s) = \prod_j \pi_j(a_j|o_j)$, $\log\pi(\mathbf{a}|s) = \sum_{j=1}^N \log\pi_j(a_j|o_j)$; omitting peers under-accounts entropy by $N\times$ and makes the $N$ critics mutually inconsistent. |
| **High** | Masking / Momentum Bug | `benchmarl_matd3_reference.py:176-188` | **Unmasked pre-tanh reg & dead-agent Adam drift**: `z.square().mean()` (L182) penalizes inactive UAVs, and `opt.step()` runs even when agent `i` is inactive in every batch row. |
| **High** | Neighbor82 ABI | `benchmarl_matd3_reference.py:33, 45-49, 91`; `canonical_continuous.py:46-59, 77-78` | Locked to `act_dim = 2` and `event_driven_comm_action_torch` (`compact_3` mask `obs[..., -3:]`), completely incompatible with Neighbor82's 8-way routing mask (`obs[..., -8:]`) and learned RF power heads. Also lacks XY unit-disk projection. |
| **Medium** | Loss Scale Inconsistency | `canonical_continuous.py:232 vs 416` | `CanonicalContinuousMATD3` uses `mse(q1, y) + mse(q2, y)` while `CanonicalContinuousMASAC` uses `0.5 * (mse(q1, y) + mse(q2, y))` (2× critic gradient scale mismatch). Both also suffer from sequential `N`-agent Python loops, unfused Adam, per-param `mul_/add_`, and `.item()` syncs. |

---

### 2.6 Core Infrastructure (`parallel_critics.py`, `precision.py`, `one_hop_replay_v383.py`, `train_one_hop_power_v365.py`)

1. **`core/one_hop_replay_v383.py:15, 27, 46-47`**: Entire replay buffer is CPU-resident (`device='cpu'`). Every `add_batch` copies GPU tensors to CPU (`L27`), and every `sample` indexes on CPU via NumPy `rng.choice(..., replace=False)` (`L46`) before the learner copies the batch back to GPU (`hybrid_matd3_v344.py:192-197`).
2. **`scripts/gpu/train_one_hop_power_v365.py:158, 186, 254-256, 301-327, 374-383, 437-439`**:
   - Calls `make_one_hop_world_v365(...)` without `device='cuda:0'`, running Warp on CPU while `learner_device='cuda:0'`.
   - Performs ~15 `.numpy()` host transfers per env step for energy/MAC stats.
   - Good practice already present: **correctly separates `terminated` (L416, stored in replay) from `done` (L417, used for `auto_reset_gpu()` and episode stats)**.
3. **`core/parallel_critics.py:19-26`**: Uses `torch.vmap(functional_call)` over stacked parameter dicts — clean for independent critics without BatchNorm, but recreates the stacked dict every call. Using a dedicated batched `EnsembleMLP` (`torch.bmm` over `[N, in, out]` weights) is simpler, faster under `torch.compile`, and requires zero `vmap` tracing overhead.
4. **`core/precision.py`**: AMP FP16/BF16 `GradScaler` machinery adds complexity, dynamic step skips (which desync delayed actor/target clocks), and numerical risk for small `[256, 256]` RL MLPs where FP32 TensorCore/CUDA compute is already memory-bandwidth/launch-bound, not FLOP-bound. Canonical baselines should be **strictly FP32**.

---

## 3. Trainer-Learner Contract (from `train_one_hop_power_v365.py` & `one_hop_world_v365.py`)

Any canonical `MATD3` or `MASAC` drop-in for Neighbor82 must satisfy:

- **Observations**: `obs: float32[E, N, O]` (`N=6`, `O ∈ {95, 96, 90, 91, 60, 61}` or pruned `{94, 93, 89, 88, 59, 58}`).
  - `active = obs[..., 9] > 0.5` (`bool[E, N]`): `True` if UAV battery alive, `False` if retired.
  - `valid_dest = (obs[..., -D:] > 0.5) & active[..., None]; valid_dest[..., 0] = True` (`bool[E, N, D]`, `D=8`: `0=SILENT, 1..6=UAV0..5, 7=GCS`; self-slot `u+1` is always `False`).
- **Global State**: Optional `state: float32[E, S]`. When omitted (default Neighbor82), centralized critic input is `obs.flatten(1)` (`S = N * O`), with **zero duplicate state storage in replay**. When privileged state is provided, store only `privileged_state` and concatenate `[obs.flatten(1), privileged_state]` on sample (FastTD3 `playground_mode`).
- **Actions**:
  - `continuous: float32[E, N, C_exec]` (`C_exec ∈ {4, 5}`: `[ax, ay, p_hello, p_data, (p_ack)]`).
    - Flight `(ax, ay)`: unit-disk `||xy|| <= 1`, `(0, 0)` when `~active`.
    - Radio powers: normalized in `[-1, 1]` corresponding to `[0.025, 0.5] W`, affine-compressed to `[-1, -1 + 2*(P_cap - 0.025)/0.475]` when `P_cap < 0.5 W`, fixed constants injected for frozen power modes (`fixed_hello_learn_data`, `fixed_both_learn_route`), and `-1.0` (`P_MIN`) when `~active`.
    - Actor only outputs `C_policy ∈ {2, 3, 4, 5}` trainable continuous dimensions.
  - `destination: int64[E, N]` in `{0..D-1}`, guaranteed `valid_dest.gather(-1, dest[..., None]).all()` and `0` (`SILENT`) when `~active`; `one_hot: float32[E, N, D]`.
- **Reward & Termination**: `reward: float32[E]` (or `[E, N]` for per-agent rewards), `terminated: float32[E]` (strictly true terminal; **never** time-limit truncation).

---

## 4. Clean Canonical FP32 `MATD3` & `MASAC` Baseline Specification

### 4.1 Core Design Principles (Zero Hacks, Strict FP32, Zero-Sync GPU)

1. **Strict FP32 Everywhere**: Models, activations, losses, optimizers, and GPU replay buffer are all `torch.float32` (except `uint8` for discrete action indices and terminal/done flags). Zero AMP, zero FP16 quantization.
2. **Plain Canonical MLPs**: `[256, 256]` ReLU with PyTorch default initialization, no BatchNorm, no LayerNorm by default (optional `layer_norm: bool = False` for ablations).
3. **Unified Hybrid Action Adapter (`Neighbor82ActionAdapter`)**: Single stateless helper shared by `act()`, `target_actions()`, and `update_actor()`:
   - Maps `policy_cont ∈ [-1, 1]^{C_policy}` → `exec_cont ∈ [-1, 1]^{C_exec}` via differentiable affine power-cap compression + constant injection for fixed radio heads + inactive masking (`xy=0, p=-1`).
   - For **MATD3**: applies differentiable unit-disk projection `xy / ||xy||.clamp_min(1.0)` inside the adapter so actor, target, critic, and Warp physics see identical actions.
   - For **MASAC**: to preserve exact `TanhNormal` log-probability without a non-diagonal disk-projection Jacobian, the stochastic policy operates cleanly on $[-1, 1]^{C_{\text{policy}}}$ (`log_std ∈ [-5.0, 2.0]`, exact stable Jacobian `2*(log 2 - u - softplus(-2u))`), stores the policy's `exec_cont` (with affine power-cap + inactive masking) in replay, and lets the environment apply radial disk clamping on `(ax, ay)` as part of transition dynamics. *(Note: both MATD3 and MASAC can share this exact box-to-env convention for 100% symmetric action ABIs, or MATD3 can enable `project_xy=True`.)*
4. **Clean Masked Discrete Head (Zero Double-Log, Zero Gradient Leakage)**:
   - Always consume raw `logits_disc` directly.
   - Build `valid = (obs[..., -D:] > 0.5) & active[..., None]; valid[..., 0] = True`.
   - **Safe Masked ST-Gumbel-Softmax**:
     ```python
     def masked_st_gumbel_softmax(logits: Tensor, valid: Tensor, tau: float = 1.0) -> Tensor:
         u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
         g = -torch.log(-torch.log(u))
         masked = ((logits + g) / tau).masked_fill(~valid, -1e9)
         y_soft = F.softmax(masked, dim=-1)
         y_hard = F.one_hot(masked.argmax(dim=-1), logits.shape[-1]).to(logits.dtype)
         return y_hard - y_soft.detach() + y_soft
     ```
   - **Safe Masked Exact Entropy (MASAC)**:
     ```python
     masked_logits = logits.masked_fill(~valid, -1e9)
     log_probs = F.log_softmax(masked_logits, dim=-1)
     probs = log_probs.exp().masked_fill(~valid, 0.0)
     entropy_d = -torch.where(valid, probs * log_probs, torch.zeros_like(probs)).sum(dim=-1)
     ```
5. **Unified Shared-Parameter & Independent-Parameter CTDE (`share_actor`, `share_critic`)**:
   - **`share_actor=True`**: Single MLP `(O + N) → [256, 256] → heads` with one-hot agent ID appended; single `(B*N, ...)` forward pass.
   - **`share_actor=False`**: Batched `EnsembleMLP` with parameter tensors `(N, out, in)` executed via `torch.bmm` (1 GPU kernel launch for all `N` agents, zero Python loops, `torch.compile`-friendly).
   - **`share_critic=True`**: Single twin critic `Q1, Q2: (S + N*A) → [256, 256] → 1`.
   - **`share_critic=False`**: Batched twin `EnsembleMLP` (`N` independent Q1/Q2 networks evaluated in parallel via `torch.bmm`), with **per-critic** loss `mse(q1_i, y_i) + mse(q2_i, y_i)` and **per-critic** gradient norm clipping (preserving exact per-agent clip scale).

### 4.2 Canonical FP32 `MATD3` Specification

- **Target Policy Smoothing** (`torch.no_grad()`):
  - Continuous trainable dims: `c' = clip(tanh(z'_c) + clip(N(0, 0.2), -0.5, 0.5), -1, 1)` → `adapter(c', active')`.
  - Discrete dims: **deterministic masked `argmax`** (`one_hot(masked_logits'.argmax(-1), D)`), forced to `SILENT` when `~active'`.
- **Clipped Double-Q Target**:
  - `y = r + gamma * (1.0 - terminated) * min(Q1_tgt(s', a'), Q2_tgt(s', a'))`.
- **Critic Loss**:
  - Pure MSE: `L_Q = F.mse_loss(q1, y) + F.mse_loss(q2, y)` (per critic if `share_critic=False`).
- **Delayed Actor Update (`updates % policy_delay == 0`, `policy_delay = 2`)**:
  - Freeze critic params (`critic.requires_grad_(False)`), unfreeze in `finally`.
  - **Case A (`share_actor=True, share_critic=True`, team reward)**:
    - Single-pass joint policy evaluation `(B, N, A)`: `a_pi = adapter(tanh(z_c), st_gumbel(z_d, valid), active)`.
    - `L_pi = -Q1(s, a_pi).mean()` (BenchMARL shared-group objective; $O(B)$ critic pass).
  - **Case B (`share_actor=False` or counterfactual CTDE)**:
    - For each agent $i$, substitute ONLY agent $i$'s policy action `a_pi[:, i]` into detached replay joint actions `a_replay`, keeping peers $j \neq i$ fixed (MADDPG Eq. 5 / Ackermann Alg. 1).
    - Compute all `N` substitutions in one batched call (`forward_shared_state` if `share_critic=True`, or batched `EnsembleMLP` if `share_critic=False`).
    - Weight each agent's loss by `active[:, i]` normalized by `active[:, i].sum().clamp_min(1.0)` (zero gradient for dead rows; no `bool(active.any())` sync needed if using branchless masked Adam or when `B >= 256` where every agent is active).
  - Optional `pre_tanh_reg: float = 0.0` (canonical default `0.0`; if enabled, masked strictly by `active`).
- **Polyak Soft Update** (`tau = 0.005`, only on delayed actor steps):
  - `torch._foreach_lerp_(target_params, source_params, tau)`.

### 4.3 Canonical FP32 `MASAC` Specification

- **Stochastic Policy**:
  - Continuous: `TanhNormal(mean, exp(clamp(log_std, -5.0, 2.0)))`, exact Jacobian `log_pi_c = (N_logp - 2*(log 2 - u - softplus(-2u))).sum(-1) * active`.
  - Discrete: Masked categorical `probs`, exact `entropy_d`, and `act_disc = masked_st_gumbel_softmax(logits, valid, tau=1.0)` (or optional exact enumeration over `K` valid routes via `forward_shared_state` when `share_actor=False`).
- **Soft Bellman Target** (`torch.no_grad()`):
  - Joint team entropy (summed over active agents):
    $$\mathcal{E}(s') = \sum_{i=1}^N \mathbb{I}[\text{active}'_i] \left(\alpha_{c,i} \log \pi_{c,i}(a'_{c,i}|o'_i) - \alpha_{d,i} H(\pi_{d,i}(\cdot|o'_i))\right)$$
  - `y = r + gamma * (1.0 - terminated) * (min(Q1_tgt(s', a'), Q2_tgt(s', a')) - E(s'))`.
  - *(Note: even with `share_critic=False` on a shared team reward, every critic regresses the full team soft return using $\mathcal{E}(s')$, fixing the `CanonicalContinuousMASAC` bug!)*
- **Critic Loss**:
  - Pure MSE: `L_Q = F.mse_loss(q1, y) + F.mse_loss(q2, y)` (consistent with MATD3).
- **Actor Loss**:
  - Freeze critic params (`requires_grad_(False)`).
  - `share_actor=True, share_critic=True`: `q_pi = min(Q1(s, a_pi), Q2(s, a_pi))`, `L_pi = (E(s) - q_pi).mean()`.
  - `share_actor=False`: counterfactual per-agent substitution `(a_replay_{-i}, a_pi_i)` with batched critic evaluation, weighted by `active[:, i]`.
- **Dual Auto-Tuned Temperatures (`log_alpha_c`, `log_alpha_d`)**:
  - Shape `(1,)` if `share_actor=True` else `(N,)`, clamped to `[-10.0, 2.0]`.
  - Continuous target: `target_h_c = -float(cont_policy_dim)` (automatically `-4.0` for `learned_both`, `-3.0` for `fixed_hello_learn_data`, `-2.0` for `fixed_both_learn_route`).
  - Discrete target: `target_h_d = ratio * log(valid.sum(-1).clamp_min(1.0))` (default `ratio = 0.5`).
  - **Row-wise masked losses**:
    - `L_alpha_c = -(log_alpha_c * (log_pi_c.detach() + target_h_c) * active).sum(0) / active.sum(0).clamp_min(1.0)`
    - `multi_opt = active & (valid.sum(-1) > 1)`
    - `L_alpha_d = -(log_alpha_d * (target_h_d - entropy_d.detach()) * multi_opt).sum(0) / multi_opt.sum(0).clamp_min(1.0)`
  - **Branchless Masked Adam for `log_alpha`** (zero host syncs!): update `m, v, step, p` elementwise with `torch.where(has_samples, new_val, old_val)` where `has_samples = active.any(0)` (or `multi_opt.any(0)`), all in FP32 with **zero `if not bool(mask.any())` syncs**.
- **Polyak Soft Update** (`tau = 0.005`, every step):
  - `torch._foreach_lerp_(target_critic_params, critic_params, tau)`.

### 4.4 GPU-Resident FP32 Ring Replay Buffer (FastTD3 + FlashSAC Pattern)

To eliminate both FP16 quantization loss (`vanilla.py:94-97`) and CPU↔GPU bottleneck (`one_hop_replay_v383.py:15`):
- **Layout**: `(E, T, ...)` on CUDA (`E = num_envs = 1024`, `T = 977` → `1,000,448` transitions).
- **Zero-Duplication Storage (FP32)**:
  - `obs`: `float32[E, T, N, O]` — **2.28 GiB** at `1M` steps (`N=6, O=95`).
  - `next_obs` **deduplicated**: on non-reset steps (`done[e, t] == 0`), `next_obs[e, t] ≡ obs[e, (t + 1) % T]`. Only reset transitions (`done[e, t] == 1`, typically ~0.5–1% of steps) read from a small auxiliary `terminal_next_obs` ring buffer indexed by `term_slot: int32[E, T]` (`-1` if non-reset). Saves **2.25 GiB**!
  - `state` **deduplicated**: when `state = obs.flatten(1)`, store nothing extra (saves **4.56 GiB**!). If privileged state exists, store only `priv_state: float32[E, T, S_priv]`.
  - `mask` **deduplicated**: slice directly from `obs[..., -D:] > 0.5` on sample (saves **0.10 GiB**).
  - `act_cont`: `float32[E, T, N, C_exec]` (**0.096 GiB**).
  - `act_disc_idx`: `uint8[E, T, N]` (**0.006 GiB**, converted to `F.one_hot(..., D).float()` on sample).
  - `reward`: `float32[E, T]`, `terminated`: `uint8[E, T]`, `done`: `uint8[E, T]` (**0.006 GiB**).
- **Total VRAM at 1,000,000 full FP32 transitions**: **~2.41 GiB** (fits easily on a single 15 GiB Tesla T4 with >12 GiB headroom, zero FP16 loss, contiguous slice writes `buf[:, ptr] = batch`, zero host syncs).

### 4.5 Execution & Compilation Checklist (FastTD3 / FlashSAC Alignment)

- `optim.Adam(..., fused=True)` on CUDA for all actors and critics.
- `optimizer.zero_grad(set_to_none=True)` everywhere.
- `torch.compile(learner.update_step, mode="reduce-overhead")` with `torch.compiler.cudagraph_mark_step_begin()` before each compiled step.
- Zero `.item()`, `.cpu()`, `bool(tensor.any())`, or `float(tensor)` calls inside `act()`, `add_batch()`, or `update_step()`.
- Move `OneHopWorldV365` to `device='cuda:0'` so rollout + replay + learner stay 100% GPU-resident; transfer scalar metrics to host only every `log_interval` steps via a single stacked tensor.
