# Agent 2B — Independent Full Codebase, Scenario & Verification Audit (V398)

- **Target Workspace**: `/working_dir/c_1576c711e877ab7e/work_v398/` (read-only audit; zero files modified)
- **Scope**:
  1. 264 remaining CPU failures, 163/142 historical issues, and Full CUDA World status
  2. V397/V398 code changes, regressions, and live `py_compile` / `pytest` verification
  3. Speed, strict FP32 accuracy, and convergence bottlenecks in `baselines_clean/` for Kaggle 2×T4 (`num_envs=1024`, `replay=1M`, `batch_size=2048`)

---

## 1. 264 Remaining CPU Failures, 142 Historical Issues & Full CUDA World Status

### 1.1 Breakdown of `REMAINING_CPU_FAILURES_V397.json` (264 failure elements / 259 unique test cases)

| Observed Category | Count | Adjudication Summary |
|---|---:|---|
| `behavior_or_other_needs_adjudication` | 54 | **Contains 2 confirmed REAL production/legacy code bugs** (`event_finish_v383.py:224-225`, `events_v67.py:90-101`); majority of remainder are stale tests superseded by V365–V396 spec changes (see §1.2–1.3) |
| `historical_frozen_source_guard` | 50 | Expected after intentional V394–V397 patches to frozen source files |
| `requires_cuda` | 39 | Environment limitation (no CUDA GPU in CPU gate runner) |
| `hash_or_pin_assertion` | 33 | Stale SHA/pin assertions from earlier versions |
| `upstream_checkout_metadata` | 33 | `third_party/UavNetSim` submodule checkout pin mismatch (`5ac7855d` vs `c2703f24`) or uninitialized submodule |
| `historical_layout_or_size_contract` | 13 | Line-count caps (e.g., `run_v81_real_rollout.py` 1133 > 500, `runtime_v67.py` 462 > 450) and file count/layout checks |
| `source_text_contract` | 13 | Source-regex assertions broken by refactoring |
| `external_evidence_missing` | 9 | Hardcoded `/home/aduy/Downloads/gpu_evidence/...` paths absent in portable archive |
| `legacy_configuration_lock` | 8 | `V288 locks no shield, Zhang force, and disables legacy cognitive reward` |
| `legacy_kernel_call_abi` | 7 | Old unit tests calling Warp kernels with superseded arg counts (`_v215_post_reward_disk_excess` 7 vs 8; `_sense_visible_radius_v267` 18 vs 19; `step_v316_masked_chunk` 10 vs 12) |
| `historical_git_object_unavailable` | 3 | Git history not present in unpacked zip |
| `manifest_or_inventory_contract` | 2 | Archive inventory/manifest diffs |

### 1.2 Confirmed REAL Unfixed Code Bugs (Active & Legacy)

1. **[P0 / CRITICAL — ACTIVE PRODUCTION BUG] V365 One-Hop Relay Guard Completely Bypassed in DSDV (`route_mode == 2`)**
   - **Location**: `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:224-225`
   - **Code**:
     ```python
     allow_relay = ((dims.route_mode == 2 and ptype == PKT_DATA)
         or (hops <= dims.max_hops and (vis & (wp.uint32(1) << wp.uint32(rx))) == wp.uint32(0)))
     ```
   - **Root Cause**: The historical D4-06 patch unconditionally short-circuits `allow_relay` to `True` whenever `dims.route_mode == 2 and ptype == PKT_DATA`. Because production Neighbor82 (`make_one_hop_world_v365`) runs with `route_mode == 2` (DSDV) and enforces strict one-hop routing by setting `q_visited = 0b0111111` (forbidding all middle UAVs), `allow_relay` now **ignores both `q_visited` and `dims.max_hops`**.
   - **Impact**: An in-flight DSDV route change silently relays a direct-to-GCS packet through an unselected middle UAV, violating the V365/Neighbor82 one-hop action contract and re-enabling DSDV forwarding loops.
   - **Failing Proof**: `tests/test_v365_optional_one_hop_power.py::test_in_flight_dsdv_route_change_cannot_relay_to_unselected_middle_uav` (`observed['guarded_packet']` is `True`, yet `stats_gcs == 1` instead of `0`).

2. **[P0 / CRITICAL — ACTIVE BLOCKER] Full CUDA World Unusable (0/5 Smoke Passes; 600s JIT/CUBIN Timeout + V330 CUDA Guard)**
   - **Location**: `docs/v397_root_cause/GPU_WORLD_STATUS_V397.md`; `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:125-126`
   - **Observed Evidence**: All 5 isolated V397 full CUDA World trials (noinline-all PTX, forward-only, forward-only + unroll=0, CUBIN O3, CUBIN O0) observed **0 CUDA steps** (4 timed out at ~600.7s during NVRTC/PTX JIT/CUBIN compilation; 1 SIGTERM at 324.6s). Disabling unrolling reduced CUDA source 1.071 MB → 0.977 MB, but PTX remained **57.63 MB** (57.65 MB → 57.63 MB).
   - **Guard**: `mission_v80.py:125-126` still raises `ValueError` if `source_dynamic_phy_v330` is enabled on CUDA without `allow_unverified_cuda_v330=True` (D1-03 / D5-01). No GPU World scientific parity or production CUDA World rollout has ever been proven.

3. **[P1 / HIGH — LEGACY MAC REGRESSION] Frozen Backoff Never Resumes in `route_mode != 2`**
   - **Location**: `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:90-101` (`_prepare_starts_v93`)
   - **Root Cause**: `same_owner` is initialized to `False` and only computed inside `if dims.route_mode == 2:`. When `dims.route_mode != 2` and `s.frozen[e, r] != 0`, `same_owner` stays `False`, so the radio never resumes `s.backoff_rem[e, r]` and instead draws a fresh random backoff (`ST_BACKOFF` instead of `ST_TX`).
   - **Failing Proof**: `tests/test_v93_simultaneous_mac.py::test_equal_slot_both_radios_start_before_carrier_sense_changes[False/True-True-cpu]` (`assert [2, 2] == [3, 3]`).

4. **[P1 / HIGH — OPEN HISTORICAL ISSUES IN `AUDIT_RECORDS_163_RECHECK_V397.json` / `ISSUES_142_V397.csv`]**
   - Out of **163 audit records** (111 Domain 1–5 + 21 Track 1 overlapping + 31 Track 2 = **142 unique issues**), **0** historical evidence files are missing, but **none** are blanket-closed in V397 (`blanket_closure_claimed: false` for all 163).
   - **Unresolved / Partially Open Domain 1–5 Issues (21 non-`CPU_PASS`: 15 `PARTIAL_CPU_PASS`, 4 `DEFERRED`, 1 `NOT_REPRODUCED`, 1 `REJECTED_CONFLICT`)**:
     - `D1-03` / `D5-01` (CRITICAL/P0): CUDA execution still blocked for V330 moving PHY and legacy V365 trainer; full CUDA World uncompiled/unverified.
     - `D5-02` (P0): `gcs_information_gain_v387.py` is now GPU-native (`wp.to_torch(...).sum(dim=1, dtype=torch.float32)` at line 82 — verified!), but legacy trainers (`train_one_hop_power_v365.py`) still sync `.numpy()` per step.
     - `D5-17` (P1): `full_step_reserve_j` upper bound (`mission_v80.py:217-224`) is not formally proven for arbitrary overlapping ACK sidecar schedules in Mode 2.
     - `D5-07` (P1): Time-decay `exp(-eta * age)` in `_compute_zhang_reward_v288` lacks a complete UQ8.8 vs `raw_count` verification matrix (baseline Zhang keeps `eta=0`).
     - `D4-02` (HIGH) & `D4-08` (MEDIUM): Simultaneous-microsecond radio-index tie-breaking and direct PHY ACK vs 1 µs `source_listen_poll_due` not exhaustively stress-tested across all radio-ID permutations and busy-channel collisions.
     - `D2-18` (MEDIUM): Sensing RNG 19-bit episode key aliases if `episode >= 524,288` (guarded in `scene_v240`, key width unchanged).
     - `D3-11` (MEDIUM): CPU reference `communication/channel.py` still uses peak single-lock SINR rather than overlap-integrated SINR.
     - `D5-10` (P2, DEFERRED): `@wp.kernel` / `@wp.func` outside `if HAS_WARP:` in `diagnostic_reset_v383.py`.
     - `D5-11` (P2): `os.environ` still read per step for `UAV_V215`/`UAV_V218` in `mission_v80.py`.
     - `D1-07`, `D3-14`, `D4-10`, `D5-13` (HIGH/MEDIUM/P2): Hardcoded `dt_s = 1.0`, `6 UAV / 7 radio / gcs_id == 6`, and `1000.0` map boundary (deferred for frozen Neighbor82 spec).
   - **Unresolved Track 2 Issues (9 `PARTIAL_CPU_VERIFIED_OPEN` out of 31)**:
     - `T2-03`: Fixed-head actor MLP still allocates raw output logits for fixed RF axes (zero gradient, dead params).
     - `T2-06`, `T2-15`, `T2-26`, `T2-29`: `ZeroDriftMaskedAdamFP32` is unfused (CUDA throughput unmeasured); legacy `uav_network/algorithms/` and `train_one_hop_power_v365.py` untouched.
     - `T2-07`, `T2-12`, `T2-27`: Exact `K`-way discrete enumeration for hybrid MASAC not implemented (uses ST-Gumbel); legacy `benchmarl_matd3_reference.py` untouched.
     - `T2-19`: Target critic EMA in `CanonicalMATD3FP32` still runs inside `if self.update_steps % policy_delay == 0:` using only the delayed step's `critic_mask` (see §3.3).

### 1.3 Behavioral Failures Adjudicated as Stale/Superseded Tests (NOT Production Bugs)

Verified directly against current source code:
- **`test_v285_zhang_building_fov`**: Code (`zhang_building_fov_v285.py:55-56`) now emits `(x - bx)/map_m` (UAV minus building, per Zhang Eq.26) instead of `(bx - x)/map_m` (diff `0.11`, rel diff `2.0`).
- **`test_v333_zhang_peer65_vmax40_amax5_cpu` & `test_v336_alt100_dynamic_fov_cpu`**: Code (`zhang_peer_fov_v333.py:35-37`) now emits Zhang's `(1.0, 1.0, 1.0)` placeholder for invisible peers instead of `(0.0, 0.0, 0.0)`. *(Minor doc bug: `zhang_peer_fov_v333.py:6` docstring still says "three zeros".)*
- **`test_v353_full_flow_gate`**: Expects `cognitive > 0` at `t == 0`, which is now `0` because `enforce_xue_blackout_c3_v395=True` restricts cognitive reward to GCS-delivered scope.
- **`test_v358_g09_energy_conservation` & `test_v371_fair100mw_endurance`**: Expect legacy `full_step_reserve_j == 804.638`, superseded by V393 accel-aware reserve `828.64628638`.
- **`test_v323_original_channel_cca_sinr`, `test_v324_randomized_source_channel_cca`, `test_v329_network_source_parity_fixes`**: Synthetic test kernels poke `s.state = ST_TX` directly without calling `_start_v67` or `_source_overlap_energy_v384`, leaving `s.frame_tx_power = 0.0` (read by `_v337_main_tx_w` in `frame_rf_v383.py:12-14`) and `s.rx_rf_exposure_v383 = 0.0` (read by `_source_frame_sinr_v319` in `source_overlap_v383.py:121`).
- **`test_v367_cpu_world_cuda_learner`**: Expects `ValueError` from old unconditional CUDA World rejection, which D5-01 partially relaxed.

---

## 2. V397/V398 Code Changes, Regressions & Live Verification

### 2.1 Patch & Review Audit
- **Missing File Note**: `docs/v397_root_cause/INDEPENDENT_REVIEW_V397.md` does not exist in `work_v398/`; independent review coverage is in `docs/v398_method_trials/INDEPENDENT_REVIEW_V398_ROUND1.md` and `docs/v398_method_trials/INDEPENDENT_REVIEW_V398.md`.
- **`SOURCE_CHANGES_V397.patch`** (2,390 lines; 17 modified existing files + 20 new V397 files) and **`SOURCE_CHANGES_V398.patch`** (51 active files: 17 modified existing + 34 new):
  - **Only 1 production file in `baselines_clean/` was modified**: `baselines_clean/matd3_benchmarl_fp32.py:121` tightened `learned_cont_mask` to `[x is None and self.power_scale > 0.0 for x in fixed_normalized]`, fixing zero-range RF pre-tanh L2 regularization leakage. No regressions introduced.
  - **Audit script fixes verified**: `compare_zhang_max_sum_v363.py` and `v178_ds_monitor.py` upgraded `logmf`/`logme` to `wp.float64` and aligned `production_reward_check` with C3 GCS scope, truth gating, and once-per-cell; `compare_rf_controlled_v374.py` fixed `backoff_rem` slicing to `:n_radio` (excluding packed ACK metadata); `compare_rf_six_arm_v372.py` updated energy ledger fields (`energy_ack_tx_j`, `energy_retired_reserve_j`, `energy_battery_rounding_j`).
  - **V398 Round 1 P2 Resolution Verified**: `probe_world_startup_v396_f18d0de6.py` (SHA256 `f18d0de6...367afa6d`) is preserved and verified before `Popen` in `run_cuda_world_warm_trial.py`.
- **No regressions** were found in the V397/V398 deltas themselves.

### 2.2 Live Read-Only Verification (`py_compile` & `pytest`)
- **`py_compile`** across all 24 files (`baselines_clean/*.py` + `tests/test_v395_*.py`): **24/24 passed, 0 syntax errors**.
- **`pytest`** on `baselines_clean/test_baselines_and_replay.py`, `baselines_clean/test_unified_e2e_v395.py`, and `tests/test_v395_*.py`:
  - **Packaging/Config Defect Found**: Running bare `pytest` fails during collection of `tests/test_v395_track3_memory_preflight.py` with `ModuleNotFoundError: No module named 'zhang_xue'`, because `pyproject.toml:21-22` sets `testpaths` without setting `pythonpath = [".", "research/zhang_xue/src"]`.
  - **With `PYTHONPATH=.:research/zhang_xue/src`**: **132 passed, 0 failed, 1 warning** (113.15s on CPU).

---

## 3. Speed, Strict FP32 Accuracy & Convergence Bottlenecks in `baselines_clean/` (Kaggle 2×T4 Target)

Target workload: `num_envs=1024`, `replay=1M` (`T=977`, `1,000,448` transitions), `batch_size=2048`, 2× NVIDIA T4 (15 GiB VRAM each), strict FP32.

### 3.1 Strict FP32 Compliance & VRAM Budget
- **Strict FP32**: **PASS**. Both `unified_e2e_train_eval_2xt4.py:109-115` and `fast_train_eval_2xt4.py:54-58` enforce `torch.set_float32_matmul_precision("highest")` and disable TF32 (`allow_tf32 = False` for matmul and cuDNN). Zero `float16`, `bfloat16`, `autocast`, or `GradScaler` calls exist in `baselines_clean/`. The only `float64` casts are non-hot-path replay stats (`gpu_ring_replay_1m_fp32.py:457-462`).
- **VRAM Budget (`GpuRingReplayFP32`)**: Exact computed footprint for `E=1024, T=977, N=6, obs_dim=90, cont_dim=4, disc_dim=8, boundary_capacity=32768` is **2.187 GiB** (`2,239.4 MiB`, dominated by `obs` at `2.013 GiB`). Fits comfortably on a single 15 GiB T4.

### 3.2 Performance Bottlenecks (Ranked by Impact on Kaggle 2×T4)

1. **[CRITICAL] CPU-Bound Warp World + PCIe Transfer Bottleneck**:
   - Because Full CUDA World fails to compile within 600s (§1.2 #2), real-world training must run `WarpParallelMissionV80` on CPU while learners run on T4. At `num_envs=1024`, CPU Warp stepping + host-to-device transfer of `(1024, 6, 90)` FP32 obs every step severely throttles SPS and leaves T4 GPUs mostly idle.
2. **[HIGH] Unfused Per-Parameter Python Loop in `ZeroDriftMaskedAdamFP32.step()` (`baselines_clean/zero_drift_adam_fp32.py:47-67`)**:
   - Launches **~15–20 separate eager CUDA kernels and allocates ~9 temporary tensors per parameter** (`zeros_like`, `full_like(b1)`, `pow`, `full_like(b2)`, `pow`, `where` ×4, `copy_` ×4), recomputing bias-correction `bc1`/`bc2` inside the parameter loop even though `step` is identical across parameters in an optimizer.
   - Replaces `Adam(fused=is_cuda)` (note: docstrings in `matd3_benchmarl_fp32.py:18`, `masac_benchmarl_fp32.py:21`, `fast_matd3_simbav2_fp32.py:18`, and `flash_masac_dist_fp32.py:7` still falsely claim `Adam(fused=is_cuda)`).
   - **Recommendation**: Precompute `bc1`/`bc2` once per optimizer step and vectorize with `torch._foreach_*` or a fused Triton/CUDA kernel, or benchmark `--compile` on T4.
3. **[HIGH] Redundant Double `_read_obs()` Per Env Step (`baselines_clean/unified_e2e_train_eval_2xt4.py:746, 766`)**:
   - `WarpOneHopZeroSyncAdapter._step_impl` calls `self._read_obs()` before `auto_reset_gpu()` AND calls `self._read_obs()` again unconditionally after `auto_reset_gpu()` on **every single step**—even though for horizon 1000, `done` is all-False on ~99.9% of steps. This doubles observation-assembly Warp kernel launches and tensor copies every step.
4. **[MEDIUM] Unfused Masked Polyak EMA, Per-Agent Grad Clipping & HyperDense Normalization**:
   - `_foreach_polyak_update` (`matd3_benchmarl_fp32.py:390-393`) falls back from `torch._foreach_*` to a Python `for` loop with `target.lerp` + `torch.where` + `copy_` whenever `active is not None` (which is now **always** true in all 4 learners).
   - `_clip_grad_norm_batched_or_global` (`matd3_benchmarl_fp32.py:420-426`) and `normalize_active_hyperdense_weights_` (`zero_drift_distributional_fp32.py:29-41`) similarly loop per parameter in Python.
5. **[MEDIUM] Experimental `torch.compile(..., mode="reduce-overhead")` Untested on T4 (`unified_e2e_train_eval_2xt4.py:1454`)**:
   - CUDA Graph capture (`reduce-overhead`) interacts fragilely with Python-side ring-buffer pointer state (`self._t_ptr`, `self._total_steps` in `GpuRingReplayFP32`) and has not been validated on T4.
6. **[LOW] Unconditional 3× Resampling in `GpuRingReplayFP32.sample()` (`gpu_ring_replay_1m_fp32.py:387-393`)**:
   - Draws `4 × batch_size` random `(t_idx, e_idx)` pairs and indexes `boundary_id` 4 times per update to remain branchless/zero-sync; minor overhead compared to optimizer/world.

### 3.3 Numerical Accuracy & Convergence Issues

1. **[HIGH — CONVERGENCE / GRADIENT SCALING BUG] Independent Critic (`share_critic=False`) `1/N` Loss Dilution & Cross-Agent Coupling**:
   - **Locations**: `matd3_benchmarl_fp32.py:720-724`, `masac_benchmarl_fp32.py:579-580`, `fast_matd3_simbav2_fp32.py:902-903` (and `flash_masac_dist_fp32.py` equivalent).
   - **Code**: `w = valid_agent.to(torch.float32)` has shape `(B, N)`, yet `critic_loss = ((w * err1).sum() + (w * err2).sum()) / w.sum().clamp_min(1.0)` divides by the **global scalar** $\sum_{b,i} w_{b,i}$ instead of per-agent $\sum_b w_{b,i}$.
   - **Impact**: (a) Attenuates every independent critic's gradient by $1/N = 1/6$ prior to `grad_clip_norm`, shifting the effective clip threshold by $6\times$; (b) couples alive agent $i$'s critic gradient scale to how many *other* UAVs are alive in the minibatch, violating per-agent independence.
   - **Fix**: Compute per-agent mean `((w * err1).sum(dim=0) / w.sum(dim=0).clamp_min(1.0)).sum()` (and similarly for `err2`), matching the per-agent denominator structure already used in `per_agent_loss` for independent actors.
2. **[MEDIUM — CONVERGENCE] `T2-19` Delayed Target Critic Masking in `CanonicalMATD3FP32` (`matd3_benchmarl_fp32.py:839-840`)**:
   - Target critic Polyak EMA runs only on `update_steps % policy_delay == 0` using only that step's `critic_mask`. If step $2k-1$ updated critic $i$ (alive) and step $2k$ had `critic_mask[i] == False` (all dead in that batch), critic $i$'s target update is skipped for that cycle.
3. **[MEDIUM — CONVERGENCE] MATD3 Pre-Tanh Saturation**:
   - As confirmed by V397/V398 evidence, canonical MATD3 saturates `tanh` logits rapidly without explicit pre-tanh regularization or head projection; `actor_feature_norm_fp32.py` alone bounds hidden features to unit L2 norm but does not constrain final linear weights/biases (`actor_feature_norm_fp32.py:3-4`).
4. **[PASS — NUMERICAL EDGE CASES VERIFIED CLEAN]**:
   - `c51_categorical_projection` (`fast_matd3_simbav2_fp32.py:482-496`): Exact mass conservation when `l == u` (`u_weight = 0`, `l_weight = 1`); no NaN/Inf.
   - `_radial_disk_squash` (`masac_benchmarl_fp32.py:72-84`, `flash_masac_dist_fp32.py:107-118`): Safe Taylor series for small $r^2$ and `clamp_min` before `log(tanh(r))`; no `sqrt(0)` backward NaN.
   - `normalization_fp32.py`: Parallel Welford/Chan variance and return-scaled denominator properly clamped (`clamp_min(0.0)` / `clamp_min(self.eps)`).
