# Group 1B — Independent Code & Open-Issues Audit (`scout_B.md`)

**Target Repository:** `/working_dir/c_1576c711e877ab7e/work_v394_v3/`  
**Scope:** Independent audit of all remaining open defects, GPU→CPU sync & speed bottlenecks, accuracy/resume gaps, convergence flaws, the 9 `PARTIAL_CPU_VERIFIED_OPEN` Track-2 items, and design of a unified Kaggle 2×T4 FP32 training + evaluation pipeline.

---

## Executive Summary of Critical Findings

1. **V386 `eta=0` Failure (`T3-LIMIT-10`) — Exact Line Diagnosis:**  
   `tests/test_v386_w5_uq88_count_reward.py:10` mutates `replace(w.params, static_raw_count=False, zhang_max_fusion_v364=False)` on a V336-derived world whose YAML (`production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml:44`) sets `ds_aoi_eta: 0.0`. This triggers the intentional fail-closed guard at `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:190-191` (`UQ8.8 mode requires positive ds_aoi_eta; use raw counts when eta=0`). **Fix the test** (pass `ds_aoi_eta=1e-3`); **do not weaken the validator**.
2. **Hidden GPU→CPU Synchronization Stalls (`T3-LIMIT-03` — Major New Finding):**  
   Despite being named `WarpOneHopZeroSyncAdapter`, `_step_impl()` in `baselines_clean/fast_train_eval_2xt4.py:378-471` currently triggers **30–33 blocking `bool(...).all()` GPU→CPU syncs per environment step** on CUDA:
   - `_read_obs()` is called **3× per step** (lines 381, 441, 457), with line 381 (`obs_pre`) being completely redundant.
   - Each `_read_obs()` call invokes **10–11 unguarded `bool(...).all()` host syncs** inside `actor_adapter.py:307-309,330-332` (6×), `network_peer_observation_v339.py:48` (1×), `network_peer_observation_v347.py:79` (1×), and `train_joint_radio_v345.py:36` (2× or 3× with ACK), plus a wasted `recipient_mask_v341` kernel+clone (`train_joint_radio_v345.py:46`) immediately overwritten by `hop_mask_v365` (`one_hop_world_v365.py:222`).
3. **Additional Code Bugs & Convergence/Speed Bottlenecks in `baselines_clean/`:**
   - **Unfused optimizer & Polyak loops:** `ZeroDriftMaskedAdamFP32.step()` (`zero_drift_adam_fp32.py:47-67`) launches ~12 eager kernels and allocates `zeros_like`/`full_like` per parameter per step; `_foreach_polyak_update()` (`matd3_benchmarl_fp32.py:381-384`) never hits its `_foreach_*` fast path because `active` is always passed.
   - **Warmup exploration flaw:** `fast_train_eval_2xt4.py:898-907` uses the untrained actor + `expl_noise=0.1` during warmup instead of uniform `[-1, 1]` continuous + uniform valid discrete exploration.
   - **Eval PDR data destruction (`T3-LIMIT-04`):** `evaluate_vectorized()` (`fast_train_eval_2xt4.py:594-658`) only logs `disc == 7` selections (not delivered/matured packets), and `eval_env.step()` calls `auto_reset_gpu()` before returning—wiping terminal PDR counters for early-terminating envs.
   - **Exact resume gap (`T3-LIMIT-06`):** All building blocks already exist (`agent.save`, `GpuRingReplayFP32.state_dict`, `one_hop_checkpoint_v383.world_arrays`), but `fast_train_eval_2xt4.py:997-1010` only saves policy+optimizer at run end with no `--resume-from`, no periodic checkpointing, no replay/world/adapter/RNG state.
   - **Boundary-ring telemetry gap (`T3-LIMIT-05`):** `GpuRingReplayFP32.sample()` computes `overwritten` and `valid_mask` then discards both counts.
   - **CLI/Launcher bugs:** `launch_dual_seed_mode()` (`fast_train_eval_2xt4.py:1080-1081`) drops `--self-test`/`--synthetic-self-test` on 2-GPU hosts; final-step `sps` (`fast_train_eval_2xt4.py:940`) uses `log_interval` instead of `step % log_interval`; `build_agent(..., seed=seed)` (`fast_train_eval_2xt4.py:503-522`) ignores `seed`; `reward_information_mode_v393` is hardcoded to `'zhang_oracle_v392'` (`fast_train_eval_2xt4.py:429`).

---

## 1. Exact Diagnosis of V386 `eta=0` Failure & Known Test Limits

### 1.1 Exact Call Chain & Root Cause (`tests/test_v386_w5_uq88_count_reward.py`)

From `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log:5-225`:
- **Failing test:** `tests/test_v386_w5_uq88_count_reward.py::test_uq88_stored_256_represents_one_evidence_not_256_observations` (1 failed, 164 passed, 12 skipped, stopped on `-x`).
- **Exact trace:**
  1. `tests/test_v386_w5_uq88_count_reward.py:9`: calls `make_radio_energy_world_v345(envs=1, enabled=True, idle_power_w=.2, rx_power_w=.25)`.
  2. `scripts/gpu/radio_listen_world_v345.py:84`: calls `make_world_params(envs=envs, steps=12, seed=seed)`.
  3. `scripts/gpu/hello_data_experiment_v338.py:46-51`: loads frozen YAML `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml`, which defines:
     - Line 44: `ds_aoi_eta: 0.0`
     - Line 45: `static_evidence_mode: raw_u16_count` → mapped to `static_raw_count=True` at `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:291`.
  4. `tests/test_v386_w5_uq88_count_reward.py:10`: constructs:
     ```python
     w = RadioListenWorldV345(replace(w.params, static_raw_count=False, zhang_max_fusion_v364=False))
     ```
     leaving `ds_aoi_eta=0.0` inherited from the V336 YAML.
  5. `RadioListenWorldV345.__init__` → `WarpParallelMissionV79.__init__` (`mission_v79.py:138`) → `validate_v79_params` at **`research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:190-191`**:
     ```python
     if not self.static_raw_count and self.ds_aoi_eta == 0.0:
         raise ValueError("UQ8.8 mode requires positive ds_aoi_eta; use raw counts when eta=0")
     ```

### 1.2 Why This Is a Test Defect (Not a Runtime Bug) & Clean Fix

- **Physics/Contract check:** In `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:71-78`, when `static_raw_count == 0` (UQ8.8 mode), each stored unit is scaled by `wp.exp(-eta * age) * (1.0 / 256.0)`. When `eta == 0.0`, there is no exponential decay, so UQ8.8 fixed-point storage has no purpose and needlessly sacrifices 8 bits of count headroom. The fail-closed guard at `mission_v79_parameters.py:190-191` is therefore **scientifically correct** and must remain intact.
- **Exact 1-line fix** in `tests/test_v386_w5_uq88_count_reward.py:10`:
  ```python
  w = RadioListenWorldV345(replace(w.params, static_raw_count=False, zhang_max_fusion_v364=False, ds_aoi_eta=1e-3))
  ```
  Because the test sets `ledger_gen[0,0,0,78] = 1` while `episode_step[0] == 0`, `age = wp.max(0.0, float(0 - 1)) = 0.0`, so `exp(-1e-3 * 0.0) * (256 / 256.0) == 1.0` exactly—preserving the exact W5-C02 assertion (`discoveries == 0`, `discovery_bonus == 0.0`, `0 < cognitive_bonus < 30.0`) while obeying the UQ8.8 `eta > 0` invariant.

### 1.3 Other Open Test Limits from `KNOWN_TEST_FAILURES_AND_LIMITS.md`

- **Selected vs. Full-Repo Suite:** Integrated CPU suites (`D5`: 412 passed + 143 subtests) are selected subsets, not full-repo runs. Historical tests outside the selected CPU path include V101 AST string assertions and V300 audits referencing a missing Git object `f45ade` (classify as `legacy_archived` rather than hiding or silently deleting).
- **Unverified GPU Gates (`T3-LIMIT-01`, `T3-LIMIT-02`):** Zero real CUDA runs exist (no NVIDIA driver in Sandbox). Still unverified on hardware: Warp CPU↔CUDA MAC/PHY/ACK parity (`kaggle_2xt4_parity_gate_v395.py`), 1,000-step multi-seed GPU stress, 1M replay VRAM headroom, and UavNetSim packet-trace parity.

---

## 2. Deep Audit of `baselines_clean/`

### 2.1 Component-by-Component Status Matrix

| File | Verified Working (CPU) | Remaining Defects / Gaps / Bottlenecks |
|---|---|---|
| `matd3_benchmarl_fp32.py` | Strict FP32; shared + batched-`bmm` independent actor/critic; safe masked ST-Gumbel-Softmax (noise/tau before `-1e9`); deterministic masked argmax target; XY unit-disk projection; alive-masking + dead RF `-1.0` + `SILENT`; `terminated`-only bootstrap; `MSE1+MSE2`; `try...finally` critic freeze; per-agent dim-0 grad clipping; `save()`/`load()` | 1. **T2-03:** Fixed RF heads still allocate dead actor output neurons.<br>2. **T2-19 edge case:** If `valid_critic` is True on odd step and False on delayed even step (`update_steps % policy_delay == 0`), `target_critic` skips EMA (`L804-805`).<br>3. **Speed:** `_foreach_polyak_update` (`L381-384`) bypasses `torch._foreach_*` whenever `active is not None` (which is always).<br>4. Dead variable `is_cuda` (`L529`) & stale docstring claiming `Adam(..., fused=is_cuda)`. |
| `masac_benchmarl_fp32.py` | Strict FP32; shared + `bmm` independent; `TanhNormal` with `LOG_STD` in `[-5, 2]` and exact Jacobian (`project_xy=False`); safe masked `Categorical` entropy (`where(valid, p*logp, 0)`); joint team entropy sum in Bellman target; current-policy detached teammates (`T2-31`); `BranchlessMaskedAdamFP32` for `log_alpha_c/d` with `multi_opt = alive & (valid_count > 1)`; `save()`/`load()` | 1. **T2-03:** Same dead output neurons for fixed RF coords.<br>2. **T2-12 / T2-27:** Uses ST-Gumbel-Softmax only; no optional exact `K`-enumeration mode.<br>3. **T3-LIMIT-07:** `project_xy=False` vs World XY unit-disk clamping requires behavior-policy support ablation.<br>4. **Speed:** Same `_foreach_polyak_update` fallback + dead `is_cuda` (`L324`). |
| `zero_drift_adam_fp32.py` | Exact zero drift on parameters, `exp_avg`, `exp_avg_sq`, and per-agent `step` when `active[i]==False`; zero host syncs; fail-closed `load_state_dict` shape check | **Major CUDA speed bottleneck (`T2-06`/`T2-15`):** Python loop over every parameter (`L47-67`) launching ~12 small ops/param + allocating `torch.zeros_like(p.grad)` (`L53`) and `torch.full_like(new_step, b1/b2)` (`L58-59`) on every step. For `critic_opt` (where `active` is almost always all-True), this pays ~10× launch overhead vs fused/foreach Adam. |
| `gpu_ring_replay_1m_fp32.py` | Strict FP32 fail-closed; 2D `(T, E, ...)` contiguous axis-0 writes; `pending_next` makes 100% of `T*E = 1,000,448` slots sampleable; per-env non-boundary sink rows (`F + E`) avoid CUDA scatter races; `terminated`/`truncated` uint8; branchless resampling; `state_dict()`/`load_state_dict()` with schema/cursor validation | **T3-LIMIT-05 (No boundary-ring telemetry):** `sample()` computes `overwritten` before resampling (`L362`) and `valid_mask = ~overwritten` after resampling (`L372`), then discards both. No GPU counters for boundary churn, utilization (`_boundary_ptr / F`), pre-resample hit rate, or post-resample invalid rate. |
| `fast_train_eval_2xt4.py` | Strict FP32; shared Warp/Torch stream (`wp.ScopedStream`); V394 `compose_information_reward_v393`; Mode A `dual_seed` & Mode B `train_plus_async_eval`; VRAM preflight guard; fail-closed overflow/NaN check at `log_interval` | **Multiple critical gaps & bugs** detailed in §§2.2–2.5 below. |

### 2.2 `T3-LIMIT-03`: Complete Audit of Hidden GPU→CPU Syncs in `WarpOneHopZeroSyncAdapter`

`WarpOneHopZeroSyncAdapter._step_impl()` (`baselines_clean/fast_train_eval_2xt4.py:378-471`) currently suffers from **30–33 blocking GPU→CPU syncs per step** on CUDA:

| Sync Site (Exact File & Line) | Sync Statement | Calls / `_read_obs()` | Calls / Step (3× `_read_obs()`) | Fix (Preserving Legacy CPU Strictness) |
|---|---|---:|---:|---|
| `fast_train_eval_2xt4.py:381` | Redundant `obs_pre = self._read_obs()` just to get `alive` | — | **Eliminates 1 full `_read_obs()`** | Read `alive = wp.to_torch(self.world.buffers['battery'])[:, :6] > 0.0` (or pass `obs` from loop). |
| `actor_adapter.py:307-309` | 3× `bool(...all())` on `building_fov` (`zhang_obstacle3_50`) | 3 | 9 | Add `strict: bool = True` kwarg to `encode_actor_observation_v277` (default `True` for legacy; `False` on CUDA hot path). |
| `actor_adapter.py:330-332` | 3× `bool(...all())` on `local_ds` (`isfinite`, `[0,1]`, `sum<=1.0001`) | 3 | 9 | Same `strict: bool = True` guard; accumulate `~torch.isfinite(obs).all()` into `acc_invalid` on GPU and check once at `log_interval`. |
| `network_peer_observation_v339.py:48` | `if not bool(torch.isfinite(decoded).all()):` | 1 | 3 | Add `strict: bool = True` kwarg, propagate to `encode_actor_observation_v277(..., strict=strict)`. |
| `network_peer_observation_v347.py:79` | `if not bool(torch.isfinite(peers).all()):` | 1 | 3 | Add `strict: bool = True` kwarg, propagate to `network_actor85_from_world_v339(..., strict=strict)`. |
| `train_joint_radio_v345.py:36` | `if not bool(torch.isfinite(power).all()):` in `_normalize_prior_power_v385` | 2 (3 w/ ACK) | 6 (9 w/ ACK) | Add `strict: bool = True` kwarg to `_normalize_prior_power_v385` and `_obs95` / `hop_observation95_v365`. |
| **Total Hidden GPU→CPU Syncs** | | **10–11** | **30–33** | **0 syncs/step** (1 single batched `.cpu().tolist()` every `log_interval` steps) |

**Additional hot-loop overhead in `fast_train_eval_2xt4.py`:**
1. **Wasted Warp kernel + clone (`train_joint_radio_v345.py:46` vs `one_hop_world_v365.py:222`):** `_obs95` launches `mask_recipient8_v341` and clones `(E, 6, 8)` even when called from `hop_observation95_v365`, which immediately overwrites the last 8 columns with `hop_mask_v365`. Add `include_mask: bool = True` to `_obs95` (pass `False` from `hop_observation95_v365`).
2. **Per-step Python reflection:** `inspect.signature(self.world.step_radio_power)` at `fast_train_eval_2xt4.py:402` and `_filter_kwargs(agent.act, ...)` (`inspect.signature`) at `fast_train_eval_2xt4.py:478, 555` run on **every single training and eval step**. Cache both once at `__init__`.
3. **Per-step local imports:** `fast_train_eval_2xt4.py:414-416` imports `gcs_information_gain_v387`, `funded_idle_baseline_v386`, and `compose_information_reward_v393` inside `_step_impl()` on every step. Move to `__init__` or module level.

### 2.3 `T3-LIMIT-06`: Exact Checkpoint Resume Gaps

- **What already exists:**
  - `CanonicalMATD3FP32.save/load` (`matd3_benchmarl_fp32.py:815-836`) and `CanonicalMASACFP32.save/load` (`masac_benchmarl_fp32.py:686-707`) persist model weights, target networks, `log_alpha_c/d`, `BranchlessMaskedAdamFP32` buffers, `ZeroDriftMaskedAdamFP32` states, config, and `update_steps`.
  - `GpuRingReplayFP32.state_dict/load_state_dict` (`gpu_ring_replay_1m_fp32.py:417-450`) persists all ring tensors, `boundary_id`, `boundary_next_obs`, `pending_next`, `_boundary_ptr`, `_t_ptr`, `_total_steps` with strict validation.
  - `scripts/gpu/one_hop_checkpoint_v383.py:37-42` provides `world_arrays(world)` capturing every Warp array in `world.buffers`, `world.network.data`, `vars(world)`, and `vars(world.network)`, plus atomic `.tmp → .replace()` writes.
- **What is missing in `fast_train_eval_2xt4.py:997-1010`:**
  1. No `--resume-from` or `--checkpoint-interval` CLI flags; checkpoints are only written at run end and fail on overwrite (`FileExistsError`).
  2. Does NOT save `replay.state_dict()`, `world_arrays(env.world)`, adapter state (`prior_hello`, `prior_data`, `prior_ack`, `_prev_retry`, current `obs`), loop state (`step`, `total_updates`, `last_eval`, `best_eval_return`), or RNG states (`torch.get_rng_state()`, `torch.cuda.get_rng_state_all()`, `np.random.get_state()`, `random.getstate()`).
  3. **Storage & Kaggle 20 GiB disk budget:** At `E=1024, T=977`, full state is ~2.19 GiB (replay) + ~1.44 GiB (radio SoA) + ~0.05 GiB (world/model/opt) ≈ **3.7 GiB per seed** (~7.4 GiB for 2 seeds). Use **two-tier checkpointing**:
     - `latest_full_resume_seed{s}.pt`: rolling atomic overwrite every `--checkpoint-interval` outer steps (3.7 GiB/seed, fits comfortably in Kaggle's 20 GiB `/kaggle/working`).
     - `best_policy_seed{s}.pt` and `final_policy_seed{s}.pt`: lightweight policy+optimizer+manifest (~5 MiB) for evaluation and archival.
  4. **Verification contract:** Add a CPU bit-exact split-run test (run 10 steps continuously vs. 5 steps → save → restore → 5 steps) asserting identical `obs`, `reward`, `q_loss`, `pi_loss`, and model weights.

### 2.4 `T3-LIMIT-04`: Terminal Matured-PDR Evaluation Gaps

- **Why `evaluate_vectorized()` (`fast_train_eval_2xt4.py:594-658`) cannot measure true policy PDR:**
  1. `ep_gcs_tx` (`L626`) counts `disc_action == 7` **intentions**, not admitted/offered/delivered/matured packets.
  2. `eval_env.step()` (`L620`) unconditionally calls `world.auto_reset_gpu()` (`L445`) **before returning**. For any env that terminates early (`done[e] == 1` at `t < horizon - 1`), `world.network.data` PDR/cohort counters are **wiped to zero** before the end of the horizon loop!
  3. No traffic-free TTL tail exists in `evaluate_vectorized()`—packets sent in the final `< 12 s` of an episode are right-censored at cutoff instead of maturing (`evaluate_terminal_pdr_v394.py:25` requires `>= 12 s` silent tail).
- **Exact fix:**
  1. Add `auto_reset: bool = True` parameter to `WarpOneHopZeroSyncAdapter.step()` and `SyntheticNeighbor82Env.step()`. When `auto_reset=False` (eval mode), skip `auto_reset_gpu()` and mask out `done` envs so their final `world.network.data` cohorts remain frozen until the end of the eval rollout.
  2. Add `--eval-tail-silent-steps` (default `12` for Neighbor82): during the final `tail` steps of `eval_horizon`, force `disc = 0` (`SILENT`) while letting the policy continue flying (or hovering, configurable) so all offered GCS packets mature before horizon cutoff.
  3. At the end of `evaluate_vectorized()`, for `WarpOneHopZeroSyncAdapter`, call `neighbor82_snapshot_before_reset_v388(eval_env.world.network, done_np)` and `accumulate_neighbor82_completed_v387(eval_env.world.network, done_np)` **once** (1 host sync total) to report:
     - `eval_matured_valid_pdr_pct`, `eval_gcs_offered`, `eval_gcs_received`, `eval_cohort_invalid_worlds`, `eval_gcs_info_gain`, `eval_avoidable_radio_j`, and `eval_mac_retries`.

### 2.5 `T3-LIMIT-05`: Boundary-Ring Telemetry & Remaining Bugs in `fast_train_eval_2xt4.py`

1. **Boundary-ring telemetry (`gpu_ring_replay_1m_fp32.py:359-372`):**  
   Add three 0-D `int64` GPU buffers to `GpuRingReplayFP32`: `_stat_sampled_items`, `_stat_pre_resample_overwritten`, `_stat_post_resample_invalid`. In `sample()`, accumulate with zero host sync:
   ```python
   self._stat_sampled_items.add_(batch_size)
   self._stat_pre_resample_overwritten.add_(overwritten.sum(dtype=torch.int64))
   # ... after resample loop ...
   self._stat_post_resample_invalid.add_(overwritten.sum(dtype=torch.int64))
   ```
   Expose `boundary_telemetry_tensors()` returning `(_boundary_ptr, _stat_sampled_items, _stat_pre_resample_overwritten, _stat_post_resample_invalid)` so `fast_train_eval_2xt4.py` bundles them into its single `log_interval` `.cpu().tolist()` sync to log `b_util = ptr / F`, `b_churn_hit_rate`, and `b_invalid_rate` (plus warn/fail if `b_invalid_rate > 0.01`).
2. **Warmup exploration bug (`fast_train_eval_2xt4.py:898-907`):**  
   During `step < warmup_outer`, sample uniform continuous actions in `[-1, 1]` (passed through `agent.adapter.apply_continuous`) and uniform random valid discrete routes from `obs[..., -disc_dim:] > 0.5` (dead agents masked to `0`), matching `train_one_hop_power_v365.py:290-301` and standard TD3/SAC warmup.
3. **`launch_dual_seed_mode()` flag drop (`fast_train_eval_2xt4.py:1080-1081`):**  
   When `--self-test` is invoked on a 2-GPU host, `main()` sets `args.use_warp_world = False` but leaves `args.mode == "dual_seed"`. `launch_dual_seed_mode()` only appends `--use-warp-world` if True and omits `--self-test`/`--synthetic-self-test`, causing child processes to silently run real Warp! Fix: forward `--self-test` (or force `--mode single_gpu` under `--self-test`).
4. **Final-step SPS bug (`fast_train_eval_2xt4.py:940`):**  
   Replace `log_interval` with `steps_in_window = log_interval if step % log_interval == 0 else (step % log_interval)`.
5. **Ignored `seed` in `build_agent()` (`fast_train_eval_2xt4.py:503-522`):**  
   Wrap `cls(...)` construction in `with torch.random.fork_rng(devices=...): torch.manual_seed(seed)` so initialization is deterministic and isolated (matching `T2-24`).
6. **Hardcoded reward/RF options (`fast_train_eval_2xt4.py:429`):**  
   Expose `--reward-mode` (`zhang_oracle_v392`, `gcs_delivered_v393`, `gcs_balanced_v393`, `weighted_gcs_v394`), `--reward-local-weight`, `--reward-gcs-weight`, `--fixed-hello-w`, `--fixed-data-w`, `--idle-power-w`, `--rx-power-w`, and `--max-events-per-step` so research ablations do not require editing code.

---

## 3. Resolution Plan for All 9 `PARTIAL_CPU_VERIFIED_OPEN` Track-2 Items

From `audit/track2/TRACK2_31_STATUS_AFTER_CPU.json`, the 9 open items split cleanly into **5 items closable/improvable in CPU code right now** (without modifying any legacy files, preserving 100% legacy test compatibility) and **4 items that are strictly hardware-gated on real 2×T4 CUDA runs**:

| ID | Why Still `PARTIAL_CPU_VERIFIED_OPEN` | Actionable Fix (No Legacy Breakage) | Remaining Hardware Gate |
|---|---|---|---|
| **T2-03** | Fixed-head actor MLP still emits unused raw logits for fixed RF coords (0 grad, wasted params); legacy 2/3D cores unchanged. | Shrink `_MATD3Actor` / `_MASACActor` continuous head output to `learned_cont_dim = sum(adapter.learned_cont_mask)` and scatter into full `cont_dim` inside `adapter.apply_continuous` using a precomputed index buffer. Add CPU test verifying exact parameter count reduction & gradient parity. | GPU speed check only. |
| **T2-06** | `ZeroDriftMaskedAdamFP32` is unfused Python loop; `WarpOneHopZeroSyncAdapter` has unprofiled CUDA syncs (we found 30–33/step!). | 1. Eliminate all 30–33 per-step `bool(...).all()` syncs (§2.2).<br>2. Vectorize `ZeroDriftMaskedAdamFP32` via `torch._foreach_*` (shared mode: branchless `foreach_lerp_`/scaled step; independent mode: pre-allocated `beta1/beta2` tensors + batched updates) and restore `_foreach_*` fast path in `_foreach_polyak_update` when `active` is scalar/all-True.<br>3. Add CPU sync-counter regression test (monkeypatch `Tensor.item`/`Tensor.cpu`/`Tensor.numpy`/`Tensor.__bool__` to assert **0 calls** inside `step()` and `update()`). | Real T4 profiler (`nsys` / `torch.profiler`) to verify zero CUDA stream stalls and throughput. |
| **T2-07** | Legacy `benchmarl_matd3_reference.py` untouched; canonical 6×90 GPU benchmark unmeasured. | Keep legacy `benchmarl_matd3_reference.py` untouched (preserves legacy regressions). Canonical `ZeroDriftMaskedAdamFP32` already closes the math defect on CPU. | Real T4 6×90 benchmark run. |
| **T2-12** | Optional exact `K`-enumeration hybrid SAC not implemented; CUDA speed unmeasured. | Add opt-in `discrete_critic_mode: str = "gumbel_st"` (`"gumbel_st"` default vs `"exact_k"` using batched `(B, K)` enumeration for `share_critic=True`) in `CanonicalMASACFP32`, with CPU oracle test comparing exact expectation vs ST-Gumbel. | Real T4 speed comparison (`gumbel_st` vs `exact_k`). |
| **T2-15** | Legacy `matd3/masac` untouched; `ZeroDriftMaskedAdamFP32` per-param Python ops CUDA speed unmeasured. | Closed alongside **T2-06** by `_foreach_*` vectorization of `ZeroDriftMaskedAdamFP32` + `_foreach_polyak_update`. Keep legacy learners untouched. | Real T4 step-time benchmark. |
| **T2-19** | Edge case: if `critic` updates on odd step (`valid_critic=True`) and is skipped on delayed even step (`valid_critic=False`), `target_critic` skips EMA; legacy `matd3/learner.py` untouched. | In `CanonicalMATD3FP32`, register a device-resident bool buffer `_critic_updated_since_target` (shape `()` or `(N,)`): OR-accumulate `critic_mask` on every critic step, pass `_critic_updated_since_target` to `_foreach_polyak_update` at `policy_delay`, then zero it. Add CPU unit test for `[valid, invalid]` 2-step sequence. | None (100% closable on CPU). |
| **T2-26** | Legacy `core/replay.py` & `core/precision.py` untouched; real GPU memory/perf unmeasured. | Keep legacy files untouched. Canonical `GpuRingReplayFP32` + strict FP32 already satisfy the spec; add boundary telemetry (§2.5). | Real T4 `torch.cuda.max_memory_allocated()` measurement. |
| **T2-27** | Same as **T2-12**: optional exact `K`-enumeration not implemented. | Closed together with **T2-12** via opt-in `discrete_critic_mode="exact_k"`. | Real T4 speed check. |
| **T2-29** | Legacy `train_one_hop_power_v365.py` still CPU; new CUDA pipeline never profiled on T4, hidden syncs remain. | Close all 30–33 hidden syncs in `WarpOneHopZeroSyncAdapter` (§2.2) + add CPU zero-sync mock test; keep legacy `train_one_hop_power_v365.py` intact for historical regressions. | Real T4 end-to-end training run & profiler trace. |

---

## 4. Clean Unified Kaggle 2×T4 FP32 Training + Eval Pipeline Design

### 4.1 Architecture Overview

Unify the scientific rigor of `train_one_hop_power_v365.py` (contract hashing, full World+RNG+replay checkpointing, `reward_information_mode_v393`, uniform warmup, matured Neighbor82 PDR) with the GPU-native architecture of `fast_train_eval_2xt4.py` and `notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb`:

```text
Kaggle 2×T4 Notebook (V395_KAGGLE_2XT4_FP32_UNIFIED.ipynb)
 ├── Stage 0: Source Integrity & Pinned Environment
 │    • Verify ZIP CRC + RELEASE_METADATA.json git_commit
 │    • pip install -r requirements.txt (no unpinned torch/warp upgrades)
 │    • Assert torch.cuda.device_count() >= 2, wp.is_cuda_available(), T4×2, allow_tf32=False
 ├── Stage 1: Fast Fail-Closed Pre-Flight Gates (< 60s)
 │    • CPU contract suite (baselines_clean + track3 replay/trainer/preflight + fixed V386 test)
 │    • Zero-sync unit test (0 host syncs in adapter.step & agent.update)
 │    • VRAM layout preflight on cuda:0 and cuda:1 (3.626 GiB known + 3.0 GiB reserve <= 85% free)
 │    • Warp CPU↔CUDA parity gate (audit/track1/kaggle_2xt4_parity_gate_v395.py on cuda:0 AND cuda:1)
 ├── Stage 2: Mode A Dual-Seed Parallel Training (Default; 0 PCIe Sync)
 │    • Process 0 (CUDA_VISIBLE_DEVICES=0, seed=44) || Process 1 (CUDA_VISIBLE_DEVICES=1, seed=45)
 │    • Each GPU owns:
 │      - WarpOneHopZeroSyncAdapter (E=1024, Neighbor82, H=1000, shared CUDA stream, 0 syncs/step)
 │      - GpuRingReplayFP32 (T=977, 1,000,448 slots, F=32768 + GPU boundary telemetry)
 │      - CanonicalMATD3FP32 or CanonicalMASACFP32 (strict FP32, vectorized ZeroDriftMaskedAdamFP32)
 │      - Uniform random warmup (first warmup_outer_steps) -> policy exploration
 │    • Single batched GPU→CPU telemetry sync every log_interval (reward, q_loss, pi_loss,
 │      overflow/NaN flag, boundary churn/invalid rate, peak VRAM)
 │    • Periodic two-tier checkpointing every checkpoint_interval:
 │      - Rolling atomic latest_full_resume_seed{s}.pt (~3.7 GiB: model+opt+replay+world_arrays+adapter+RNG)
 │      - Lightweight best_policy_seed{s}.pt (~5 MiB, updated on best held-out eval return)
 ├── Stage 3: Held-Out Terminal Matured-PDR Policy Evaluation (Inline or Mode B)
 │    • Dedicated eval_env (E_eval=256, seed+10_000, auto_reset=False, eval_tail_silent_steps=12)
 │    • Runs full eval_horizon with deterministic policy, forcing disc=0 in final 12 steps
 │    • Single end-of-eval snapshot via neighbor82_snapshot_before_reset_v388 &
 │      accumulate_neighbor82_completed_v387:
 │      reports return, ep_len, alive_uavs, matured_valid_pdr_pct, gcs_offered, gcs_received,
 │      cohort_invalid_worlds, gcs_info_gain, avoidable_radio_j, mac_retries
 └── Stage 4: Structured Artifact Export (/kaggle/working/v395_outputs/)
      • parity_gate_gpu0.json, parity_gate_gpu1.json
      • train_metrics_seed{44,45}.jsonl, eval_terminal_pdr_seed{44,45}.json
      • best_policy_seed{44,45}.pt, latest_full_resume_seed{44,45}.pt, run_manifest.json
```

### 4.2 Exact Resource Budget per Tesla T4 (15.0 GiB VRAM, 20 GiB Disk)

- **VRAM per GPU (Mode A, `E=1024, T=977, B=2048, q_cap=200, F=32768`, strict FP32):**
  - `GpuRingReplayFP32`: `2.187 GiB` (`2,348,228,628 B`)
  - Warp UavNetSim Radio SoA (`q_cap=200`): `1.439 GiB` (`1,544,947,712 B`)
  - Inline `eval_env` (`E_eval=256`, allocated lazily or on-demand): `~0.360 GiB` (or `0 GiB` on GPU 0 in Mode B)
  - Model + Target + Optimizer + Activations + Warp JIT + CUDA Context: `~2.0–3.0 GiB` (must be measured live via `torch.cuda.max_memory_allocated()` on first T4 run)
  - **Total estimated:** `~6.0–7.0 GiB / 15.0 GiB` (well within T4 headroom, leaving `> 7 GiB` safety margin).
- **Disk (`/kaggle/working`, 20 GiB limit):**
  - 2 rolling full-resume checkpoints (`seed=44, 45`): `~7.4 GiB` (overwritten atomically via `.tmp`, never accumulated)
  - Best/final policy checkpoints + JSONL logs + parity reports: `< 0.1 GiB`
  - Extracted source tree: `< 0.2 GiB`
  - **Total disk:** `< 8.0 GiB / 20 GiB`.

### 4.3 Recommended Implementation Priority Order

1. **P0 (Correctness & Zero-Sync):** Fix `tests/test_v386_w5_uq88_count_reward.py:10` (`ds_aoi_eta=1e-3`); eliminate all 30–33 hidden GPU→CPU syncs in `WarpOneHopZeroSyncAdapter` + observation helpers (`strict=False` on CUDA); add CPU zero-sync regression test.
2. **P0 (Accuracy & Resume):** Wire full exact checkpoint resume (`T3-LIMIT-06`) using `world_arrays` + `replay.state_dict` + adapter + RNG + split-run bit-exact CPU test; fix `evaluate_vectorized` (`auto_reset=False` + 12-step silent tail + matured Neighbor82 PDR, `T3-LIMIT-04`); add `GpuRingReplayFP32` boundary telemetry (`T3-LIMIT-05`).
3. **P1 (Speed & Convergence):** Vectorize `ZeroDriftMaskedAdamFP32` & `_foreach_polyak_update` (`T2-06`/`T2-15`); fix uniform warmup exploration, `launch_dual_seed_mode` `--self-test` forwarding, `build_agent` seeding, final-step `sps`, and `T2-19` sticky `critic_updated` flag; expose `reward_information_mode_v393` & fixed RF head CLI flags (`T2-03`).
4. **P2 (Hardware Verification):** Run Stage 1–3 on real Kaggle 2×T4 (`cuda:0` + `cuda:1` parity gate, live VRAM + `nsys`/`torch.profiler` zero-sync verification, 200-step smoke → full training).
