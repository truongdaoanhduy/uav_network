# Adjudicated Pair 2 Report — Full V398 Codebase, CUDA World & 264 Remaining Failures

- **Role**: Arbiter 2 (Independent Adjudicator for Pair 2)
- **Inputs Reconciled**:
  - `audit_v398/pair2_code_A.md` (Agent 2A)
  - `audit_v398/pair2_code_B.md` (Agent 2B)
- **Primary Source Verified**: `/working_dir/c_1576c711e877ab7e/work_v398/` (read-only 3rd-agent verification against live code, `REMAINING_CPU_FAILURES_V397.json`, `GPU_WORLD_STATUS_V397.md`, and `baselines_clean/`)

---

## 1. Adjudication: CUDA World Compilation Status

### Consensus Verdict (Agent 2A + Agent 2B + Arbiter Verification)
**Real architectural / kernel-design defect in the monolithic Warp MAC kernel (`step_v67_masked` / `_step_v67_lane` + `NetworkBuffersV67`), NOT merely an external host/NVRTC/CUDA-toolkit defect.**

### Verified Separation of Code Root Cause vs. External Host Factors
1. **Real Warp Kernel Design Defect (Primary Blocker)**:
   - All **12 other Warp modules** compile and load cleanly on CUDA (`sm_86`, RTX 3060, Warp 1.18.0, CUDA Toolkit 12.9, Driver 13.0) in **0.16s–20.15s** each.
   - The sole failing module is `step_v67_masked` (`research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:21–30`), which calls `_step_v67_lane` (`events_v67.py:125–273`). Because `WarpParallelMissionV79.__init__()` invokes `reset()` → `step_v67_masked`, the CUDA world cannot instantiate.
   - **Codegen pathology**: Warp emits a **27,487-line (1.11 MB) `.cu`** translation unit containing **143 `static CUDA_CALLABLE` functions** passing the **185-field (~10.1–11.8 KB) `@wp.struct NetworkBuffersV67` by value 119 times**.
   - **Two-sided compilation trap**:
     - *Default inlining (production)*: Inlining 143 helpers inside the event `while` loop explodes CFG/register-liveness in `build_cuda` / `load_cuda`.
     - *No-inline (`TRY_NOINLINE_ALL.patch`, 39 files / 156 functions)*: NVRTC finishes PTX emission (~113s), but by-value copies of the ~10.4 KB struct onto `.param`/local stack inflate `.sm86.ptx` to **57.65 MB** (`max_unroll=0` trims it only 0.036% to **57.63 MB**). Driver PTX JIT (`load_cuda`) and direct CUBIN (`O3` and `O0`) all time out past 600s (**0/5 smoke passes, 0 CUDA steps observed** in `docs/v397_root_cause/GPU_WORLD_STATUS_V397.md`).
   - **Intentional V330 Safety Guard**: `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:125–126` also explicitly blocks `source_dynamic_phy_v330` on non-CPU devices unless `allow_unverified_cuda_v330=True` until CUDA parity is proven.
2. **External Host Factor (Secondary Aggravator Only)**:
   - The Clore host's 2-core Intel Celeron G3900 @ 2.80 GHz slows host-side compiler wall time, **but** a 57.6 MB PTX kernel with 119 by-value 10.4 KB struct copies is fundamentally non-viable for CUDA JIT/PTXAS on Kaggle T4 as well.
3. **Phase-3 Execution Decision**:
   - Decomposing `NetworkBuffersV67` (185 fields) and `step_v67_masked` (143 functions) into per-phase kernels / narrow sub-structs is a multi-week architectural rewrite **out of scope for Phase-3 surgical fixes**. Production training remains on the verified **CPU World + CUDA Learner** path (`real_cpu_world_cuda_learner_with_explicit_transfers`).

---

## 2. Adjudication: Exact Breakdown of All 264 Remaining CPU Failure Elements

Verified directly against `audit/v397_followup/REMAINING_CPU_FAILURES_V397.json` (**264 failure elements** across **259 unique test identities**; exact sum = `3 + 177 + 84 = 264`).

| Adjudicated Bucket | Elements | Share | Action in Phase 3 |
|---|---:|---:|---|
| **(a) Real remaining code bugs (2 distinct bugs)** | **3** | **1.1%** | **FIX NOW (Spec 2 Items S2-01 & S2-02)** |
| **(b) Legacy / superseded test contracts (V60–V386)** | **177** | **67.0%** | **DO NOT REVERT CODE** (intentionally superseded by V383–V398 fixes) |
| **(c) Hardware / optional-dep / external-artifact / submodule skips** | **84** | **31.8%** | **EXPECTED SKIP** in portable CPU-only environment |
| **Total** | **264** | **100.0%** | |

### (a) Real Remaining Code Bugs — 3 Failure Elements (2 Distinct Bugs; Full Consensus A + B + Arbiter)
1. **[P0 / CRITICAL — ACTIVE PRODUCTION BUG] Unconditional V365 One-Hop Relay Guard Bypass (`event_finish_v383.py:224–225`)** — **1 element**:
   - Failing test: `tests/test_v365_optional_one_hop_power.py::test_in_flight_dsdv_route_change_cannot_relay_to_unselected_middle_uav`.
   - Verified code: `allow_relay = ((dims.route_mode == 2 and ptype == PKT_DATA) or (hops <= dims.max_hops and (vis & (wp.uint32(1) << wp.uint32(rx))) == wp.uint32(0)))`.
   - Root cause: Historical D4-06 removed `visited`/`max_hops` filtering for DSDV multi-hop `PKT_DATA` (relying on `q_upstream_ttl >= n_radio + 1` at line 211), **unintentionally bypassing** `OneHopWorldV365`'s `_forbid_unselected_intermediate_relay_v365` (`scripts/gpu/one_hop_world_v365.py:135–137`), which sets `q_visited = node_mask_all ^ (1 << dst)` to forbid all intermediate UAV relays in production `route_mode == 2`.
2. **[P1 / LOW — LEGACY `route_mode != 2` ONLY] Frozen Backoff Never Resumed After DIFS (`events_v67.py:90–101`)** — **2 elements**:
   - Failing tests: `tests/test_v93_simultaneous_mac.py::test_equal_slot_both_radios_start_before_carrier_sense_changes[False-True-cpu]` and `[True-True-cpu]`.
   - Verified code: `same_owner = False` is only updated inside `if dims.route_mode == 2:`. When `dims.route_mode != 2`, frozen radios re-draw random backoff (`ST_BACKOFF`) instead of resuming `s.backoff_rem[e, r]` (`ST_TX`). Does not affect production `OneHopWorldV365` (`route_mode == 2`).

### (b) Legacy / Superseded Test Contracts — 177 Failure Elements
- **Mechanical V397 legacy buckets (126 elements)**: `historical_frozen_source_guard` (50), `hash_or_pin_assertion` (33), `historical_layout_or_size_contract` (13), `source_text_contract` (13), `legacy_configuration_lock` (8), `legacy_kernel_call_abi` (7), `manifest_or_inventory_contract` (2).
- **Adjudicated from `behavior_or_other_needs_adjudication` (51 of 54 elements)**:
  - V393 accel-aware energy reserve `828.646 J` vs legacy `804.638 J` (6: `test_v358` ×5, `test_v371` ×1).
  - V394 peer FoV invisible sentinel `1.0` vs legacy `0.0` (6: `test_v333` ×2, `test_v336` ×4).
  - V384 CCA channel selector & overlap-energy synthetic kernel fixture gaps (7: `test_v323` ×4, `test_v324` ×1, `test_v329` ×2).
  - V383 HELLO RX timestamp `s.now[e]` vs sender TX time (2: `test_v312` ×1, `test_v331` ×1).
  - V387/V395 once-per-cell & C3 GCS-scoped cognitive reward at `t=0` (2: `test_v353` ×1, `test_v366` ×1).
  - V388+ dead-UAV disk penalty skip & reset `dest = -1` sentinel (2: `test_v246` ×2).
  - V395 confirmation AoI trigger (`test_v248` ×1), V394 building FoV sign unification (`test_v285` ×1), V395/V396 CUDA probe unblock (`test_v367` ×1), V392/V393 battery obs tolerance (`test_v343` ×1).
  - Legacy V60–V86 / V158–V182 / V297 / V311 / V359 static, layout, buffer-size, and shape contracts (22).

### (c) Hardware / Optional-Dependency / External-Artifact Skips — 84 Failure Elements
- `requires_cuda` (39): CPU-only runner cannot execute CUDA-required tests.
- `upstream_checkout_metadata` (33): `third_party/UavNetSim` submodule absent or at `5ac7855d` vs legacy pin `c2703f24`.
- `external_evidence_missing` (9): `tests/test_v223_baseline_contract.py` references hardcoded `/home/aduy/Downloads/gpu_evidence/...`.
- `historical_git_object_unavailable` (3): Git object history not bundled in release archive.

### `ISSUES_142_V397.csv` Reconciliation
- 142 unique historical issues tracked: **89/89** rows with named V397 regression tests passed (`v397_failed == 0`); **53** rows have 0 one-to-one named V397 tests and remain explicitly non-blanket-closed.

---

## 3. Adjudication: `baselines_clean/`, `scripts/` & `research/` Spec, FP32, Zero-Sync & Performance Issues

1. **Strict FP32 & Zero-Sync Compliance (`baselines_clean/`) — VERIFIED PASS**:
   - Both `unified_e2e_train_eval_2xt4.py:109–115` and `fast_train_eval_2xt4.py:54–58` enforce `torch.set_float32_matmul_precision("highest")` and disable TF32 (`allow_tf32 = False`). Zero `fp16`/`bf16`/`autocast`/`GradScaler`.
   - Zero hot-loop `.item()`/`.cpu()`/`.numpy()`/`cuda.synchronize()` calls across all 4 learners and `GpuRingReplayFP32`.
   - `GpuRingReplayFP32` VRAM at `E=1024, T=977, N=6` is **2.187 GiB** (fits comfortably on 15 GiB T4).
   - V397 production delta (`matd3_benchmarl_fp32.py:121` `self.power_scale > 0.0`) is verified sound and inherited by `masac_benchmarl_fp32.py` and `flash_masac_dist_fp32.py`.
2. **Independent Critic (`share_critic=False`) Cross-Agent Loss Coupling & `1/N` Dilution — VERIFIED REAL BUG (Agent 2B + Arbiter)**:
   - Confirmed across all 4 learners (`matd3_benchmarl_fp32.py:720–724`, `masac_benchmarl_fp32.py:579–580`, `fast_matd3_simbav2_fp32.py:902–903`, `flash_masac_dist_fp32.py:914–915`): dividing `(B, N)` masked error by scalar `w.sum()` couples alive agent $i$'s critic gradient scale to how many *other* UAVs are alive (up to $6\times$ swing) and dilutes gradients by $1/N$ prior to `grad_clip_norm`.
   - **Important nuance verified by Arbiter**: In `flash_masac_dist_fp32.py:919–924`, keep `per_agent_dim0=False` because its twin critic is a vectorized `2*N` ensemble; only fix the `w` loss denominator per agent along `dim=0`.
3. **`T2-19` Delayed Target Critic Masking (`matd3_benchmarl_fp32.py:839–840` & `fast_matd3_simbav2_fp32.py:996`) — VERIFIED REAL BUG (Agent 2B + Arbiter)**:
   - Both MATD3 learners update critics every step but apply Polyak target-critic EMA every `policy_delay` steps using only the final step's `critic_mask` / `critic_active`. If agent $i$ was active on step $2k-1$ and dead on step $2k$, its target-critic update is silently skipped.
4. **Double `_read_obs()` in `WarpOneHopZeroSyncAdapter._step_impl` (`unified_e2e_train_eval_2xt4.py:746, 766`) — NUANCED ADJUDICATION**:
   - On CUDA World, calling `_read_obs()` unconditionally after `auto_reset_gpu()` is an **intentional zero-sync requirement** (checking `if done.any():` would force a GPU→CPU sync).
   - **However**, on **CPU World** (`self.device.type == "cpu"`, the active production execution path), `bool(done.any())` is a pure in-RAM check with zero CUDA sync. Gating the post-reset `_read_obs()` behind `if self.device.type == "cuda" or bool(done.any()):` (reusing `next_obs` when no CPU env finished) eliminates ~99.9% of redundant Warp observation assemblies per episode with zero sync regression.
5. **Pytest Packaging Defect (`pyproject.toml:23–24`) — VERIFIED REAL BUG (Agent 2B + Arbiter)**:
   - Bare `pytest` fails collection on `tests/test_v395_track3_memory_preflight.py` (`ModuleNotFoundError: No module named 'zhang_xue'`) because `pyproject.toml` sets `testpaths` without `pythonpath = [".", "research/zhang_xue/src"]`.
6. **Docstring Hygiene — VERIFIED (Agent 2A + 2B + Arbiter)**:
   - `zhang_peer_fov_v333.py:6` still states `"three zeros"` instead of V394's `(1.0, 1.0, 1.0)`.
   - `baselines_clean/{matd3,masac,fast_matd3,flash_masac}_*_fp32.py` module docstrings still claim `Adam(fused=is_cuda)` instead of `ZeroDriftMaskedAdamFP32`.
7. **Deferred / Out-of-Scope Items (Do NOT Touch in Phase 3)**:
   - Monolithic `step_v67_masked` / `NetworkBuffersV67` CUDA refactor; `ZeroDriftMaskedAdamFP32` custom Triton/CUDA kernel fusion (keep strict bit-exact FP32 zero-drift); `T2-03` dead fixed-head logits; `T2-07` exact K-way discrete MASAC enumeration; `D2-18` 19-bit episode key; `D3-11` legacy CPU `channel.py`; `D5-10`/`D5-11`; rewriting the 177 legacy V60–V386 tests.

---

## 4. Locked Codebase Fix Specification (Spec 2)

The Phase-3 Coding Team **MUST** implement all **6** concrete, safe, high-impact fixes below in `/working_dir/c_1576c711e877ab7e/work_v398/`, preserving strict FP32, zero-sync, and Zhang/Xue/UavNetSim parity.

### S2-01 [P0 — CRITICAL] Restore V365 One-Hop Visited Guard Without Breaking D4-06 DSDV Multi-Hop
- **File**: `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:222–225`
- **Exact Change** (zero `SimDimsV67` ABI change):
  ```python
  hops = wp.min(255, int(s.q_hops[e, tx, slot]) + 1)
  vis = s.q_visited[e, tx, slot]
  one_hop_guard_active = (
      dst >= 0
      and dst < dims.n_radio
      and vis == (dims.node_mask_all ^ (wp.uint32(1) << wp.uint32(dst)))
  )
  allow_relay = (
      (dims.route_mode == 2 and ptype == PKT_DATA and not one_hop_guard_active)
      or (hops <= dims.max_hops and (vis & (wp.uint32(1) << wp.uint32(rx))) == wp.uint32(0))
  )
  ```
- **Verification**: `pytest tests/test_v365_optional_one_hop_power.py` passes `test_in_flight_dsdv_route_change_cannot_relay_to_unselected_middle_uav` (`stats_gcs == 0`, `stats_loop > 0`) AND all V395 DSDV tests pass.

### S2-02 [P1 — SAFE LEGACY FIX] Restore Frozen Backoff Resumption for `route_mode != 2`
- **File**: `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:90–101`
- **Exact Change**:
  ```python
  if dims.route_mode == 2:
      owner_pid = _candidate_owner_pid_v395(s, dims, e, r, t)
      if s.overflow[e] != wp.uint8(0):
          return wp.uint32(0)
      same_owner = (
          owner_pid != 0
          and s.frozen[e, r] != wp.uint8(0)
          and s.backoff_rem[e, r + dims.n_radio] == owner_pid
      )
      exponent = _candidate_exponent_v395(s, dims, e, r, t)
      if s.overflow[e] != wp.uint8(0):
          return wp.uint32(0)
  else:
      same_owner = s.frozen[e, r] != wp.uint8(0)
  ```
- **Verification**: `pytest tests/test_v93_simultaneous_mac.py` passes both `[False-True-cpu]` and `[True-True-cpu]`, with zero behavior change in production `route_mode == 2`.

### S2-03 [P1 — CONVERGENCE / NUMERICAL FIX] Fix Independent Critic (`share_critic=False`) Cross-Agent Loss Coupling
- **Files**:
  - `baselines_clean/matd3_benchmarl_fp32.py:720–724`
  - `baselines_clean/masac_benchmarl_fp32.py:579–580`
  - `baselines_clean/fast_matd3_simbav2_fp32.py:902–903`
  - `baselines_clean/flash_masac_dist_fp32.py:914–915`
- **Exact Change**:
  - Keep `self.share_critic == True` branch **bit-identical** (`denom = w.sum().clamp_min(1.0)`).
  - When `not self.share_critic`, normalize each independent critic over its own valid batch rows along `dim=0` and sum across independent critics (so each agent's gradient is its exact uncoupled per-agent mean loss prior to per-agent gradient clipping):
    ```python
    if self.share_critic:
        denom = w.sum().clamp_min(1.0)
        critic_loss = ((w * err1).sum() + (w * err2).sum()) / denom
    else:
        denom_per_agent = w.sum(dim=0).clamp_min(1.0)
        critic_loss = (((w * err1).sum(dim=0) + (w * err2).sum(dim=0)) / denom_per_agent).sum()
    ```
  - *(Do NOT alter `per_agent_dim0=False` in `flash_masac_dist_fp32.py:922`.)*
- **Verification**: Add a unit test verifying that with `share_critic=False`, killing agents `1..5` does not change agent `0`'s critic gradient (`atol=1e-6`), and re-run full `baselines_clean/` + `tests/test_v395_*.py`.

### S2-04 [P1 — CONVERGENCE FIX (`T2-19`)] Accumulate Active Critic Mask Across `policy_delay` Steps in MATD3
- **Files**:
  - `baselines_clean/matd3_benchmarl_fp32.py` (init + `update()` L734, L839–840 + `save()`/`load()`)
  - `baselines_clean/fast_matd3_simbav2_fp32.py` (init + `update()` L913, L996 + `save()`/`load()`)
- **Exact Change**:
  - Initialize a device-resident bool buffer `self._pending_critic_mask` (shape `()` if `share_critic` else `(num_agents,)`, initialized to `False`).
  - On every critic update step: `self._pending_critic_mask |= critic_mask` (or `critic_active`).
  - On the delayed Polyak step (`self.update_steps % policy_delay == 0`): pass `active=self._pending_critic_mask` to target-critic Polyak update, then reset `self._pending_critic_mask.zero_()`.
  - Persist `_pending_critic_mask` in `save()` / `load()` (defaulting to `False` if absent in older checkpoints).
- **Verification**: Add a unit test where agent `0` is alive on update step 1 and dead on update step 2 (`policy_delay=2`) and verify agent `0`'s target critic still receives its Polyak update while a permanently dead agent `1` has zero drift.

### S2-05 [P1 — HIGH-IMPACT CPU-WORLD SPEEDUP] Skip Redundant Post-Reset `_read_obs()` on CPU World When No Env Reset
- **File**: `baselines_clean/unified_e2e_train_eval_2xt4.py:766`
- **Exact Change**:
  ```python
  if self.device.type == "cuda" or bool(done.any()):
      reset_obs = self._read_obs()
  else:
      reset_obs = next_obs
  ```
- **Verification**: Preserves 100% zero-sync on CUDA, eliminates ~99.9% of redundant `_read_obs()` Warp calls on production CPU World (`horizon=1000`), and passes `baselines_clean/test_unified_e2e_v395.py` with bit-identical trajectories.

### S2-06 [P2 — PACKAGING & DOC HYGIENE] Fix `pyproject.toml` `pythonpath` & Stale Docstrings
- **Files**:
  - `pyproject.toml:23–24`: Add `pythonpath = [".", "research/zhang_xue/src"]` under `[tool.pytest.ini_options]` so bare `pytest` works out of the box without manual `PYTHONPATH`.
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_peer_fov_v333.py:6`: Update `"three zeros"` → `"three ones (1.0)"`.
  - `baselines_clean/{matd3_benchmarl_fp32.py:18, masac_benchmarl_fp32.py:21, fast_matd3_simbav2_fp32.py:18, flash_masac_dist_fp32.py:7}`: Update `Adam(fused=is_cuda)` docstring references to `ZeroDriftMaskedAdamFP32`.
- **Verification**: Bare `pytest baselines_clean/test_baselines_and_replay.py baselines_clean/test_unified_e2e_v395.py tests/test_v395_*.py tests/test_v365_optional_one_hop_power.py tests/test_v93_simultaneous_mac.py -k "not cuda"` passes **100% (0 failed)** without setting `PYTHONPATH`.
