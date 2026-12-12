# Final Independent Verifier Agent 2 — Full Code Review, FP32/Zero-Sync/Spec Integrity Audit

- **Target Workspace**: `/working_dir/c_1576c711e877ab7e/work_v398/` (strictly read-only inspection; zero files modified)
- **Files Audited (10/10)**:
  1. `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py` (S2-01)
  2. `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` (S2-02)
  3. `pyproject.toml` (S2-06)
  4. `baselines_clean/matd3_benchmarl_fp32.py`
  5. `baselines_clean/masac_benchmarl_fp32.py`
  6. `baselines_clean/zero_drift_distributional_fp32.py`
  7. `baselines_clean/fast_matd3_simbav2_fp32.py`
  8. `baselines_clean/flash_masac_dist_fp32.py`
  9. `baselines_clean/unified_e2e_train_eval_2xt4.py`
  10. `baselines_clean/test_v399_antisat_and_fixes.py`

---

## Overall Verdict: **FAIL** (2 Concrete Remaining Defects; All 5 Core Invariant Pillars Otherwise PASS)

All core invariants—IEEE-754 FP32 purity, GPU zero-sync hot loops, Zhang/Xue/UavNetSim networking parity (S2-01 & S2-02), zero-drift dead-agent safety (`_BatchedLayerNormFP32`, `project_active_cont_head_`, `_pending_critic_mask`, `share_critic=False`), and vanilla checkpoint backward compatibility—**PASS**. However, live execution and line-by-line review uncovered **2 concrete defects** that MUST be fixed before final sign-off:

---

## Remaining Defects (Blocking Sign-Off)

### Defect 1 [P0 — LIVE TEST FAILURE] Stale Source-String Assertion in `test_v399_antisat_and_fixes.py:220`
- **File**: `baselines_clean/test_v399_antisat_and_fixes.py:220`
- **Observed Failure**: `pytest -q baselines_clean/test_v399_antisat_and_fixes.py tests/test_v365_optional_one_hop_power.py tests/test_v93_simultaneous_mac.py -k "not cuda"` → **1 failed, 31 passed** (`test_s2_05_cpu_world_skips_redundant_read_obs`).
- **Root Cause**: `unified_e2e_train_eval_2xt4.py:789` implements S2-05 as:
  ```python
  if self.device.type == "cuda" or bool(done.detach().numpy().any()):
  ```
  (which cleanly avoids `Tensor.__bool__` on CPU while remaining 100% zero-sync on CUDA). However, `test_v399_antisat_and_fixes.py:220` still asserts the literal string `'if self.device.type == "cuda" or bool(done.any()):'`.
- **Required Fix**: Update `test_v399_antisat_and_fixes.py:220` to match `bool(done.detach().numpy().any())` (and optionally assert behavioral skip count on a CPU world step).

### Defect 2 [P1 — SILENT PRESET OVERRIDE BUG] `build_agent` Silently Zeroes `pre_tanh_l2_weight` for `matd3` + `q1_layernorm`
- **File**: `baselines_clean/unified_e2e_train_eval_2xt4.py:906–916` (and minor `num_envs` omission at `L916, L930`)
- **Live Reproduction**:
  ```
  build_agent(algo="matd3", ..., num_envs=8, q1_preset="q1_layernorm")
  -> cfg.preset='q1_layernorm', pre_tanh_l2=0.0, cfg.num_envs=1024, rew_norm_num_envs=1024
  ```
- **Root Cause**:
  1. `build_agent` unconditionally passes `"pre_tanh_l2_weight": matd3_pre_tanh_l2` (default `0.0`) into `extra`. Inside `MATD3Config.__post_init__` (`matd3_benchmarl_fp32.py:577–579`), `_MATD3_PRESET_DEFAULTS["q1_layernorm"]["pre_tanh_l2_weight"] = 1e-3` is only applied when `self.pre_tanh_l2_weight is None`. Passing `0.0` **silently disables** the `q1_layernorm` preset's `pre_tanh_l2_weight=1e-3`.
  2. `build_agent` passes `num_envs=num_envs` to `FastMATD3SimbaV2FP32` and `FlashMASACDistFP32`, but omits `num_envs` for `CanonicalMATD3FP32` and `CanonicalMASACFP32`, leaving `cfg.num_envs=1024` (and initial `rew_norm.num_envs=1024`) even when `--num-envs != 1024`. (`ReturnScaledRewardNormalizerFP32` auto-resizes on first `update()`, so it does not crash, but saved checkpoint `config["num_envs"]` is stale.)
- **Required Fix**:
  - In `unified_e2e_train_eval_2xt4.py:906–916`, only set `extra["pre_tanh_l2_weight"] = matd3_pre_tanh_l2` when `matd3_pre_tanh_l2 > 0.0` (or `q1_preset == "vanilla"`), and pass `extra["num_envs"] = int(num_envs)` for both `matd3` and `masac`.

---

## Pillar-by-Pillar Audit Summary

### 1. Strict IEEE-754 FP32 Compliance — **PASS**
- Static scan across all 10 files found **zero** `float16`, `bfloat16`, `autocast`, `GradScaler`, or `allow_tf32 = True` occurrences.
- `_BatchedLayerNormFP32` (`matd3_benchmarl_fp32.py:235–255`), `project_active_cont_head_` (`zero_drift_distributional_fp32.py:50–147`), and `c51_categorical_projection_deterministic` (`zero_drift_distributional_fp32.py:150–206`) operate strictly in `torch.float32` (with integer index/activation-count tensors in `torch.int64`).

### 2. Zero-Sync Hot Loops — **PASS**
- Static scan across all 9 non-test files confirmed **zero** `.item()`, `.cpu()`, `.numpy()`, `torch.nonzero`, `torch.unique`, `Tensor.__bool__`, or `cuda.synchronize()` calls inside `act()`, `update()`, or CUDA `step()`.
- `unified_e2e_train_eval_2xt4.py:789` (`if self.device.type == "cuda" or bool(done.detach().numpy().any()):`) short-circuits on `self.device.type == "cuda"` so CUDA hot loops never touch `.numpy()` or `bool(...)`, while CPU World skips ~99.9% of redundant post-reset `_read_obs()` calls.
- All `.cpu()` / `cuda.synchronize()` calls in `unified_e2e_train_eval_2xt4.py` are strictly confined to checkpoint serialization (`L241–253, L599–611, L1058–1079`), end-of-eval summary (`L1241`), periodic logging (`L1661`), and benchmark timing (`L1764`).

### 3. Zhang (2024) + Xue (2026 Blackout) + UavNetSim-v1 Networking — **PASS**
- **S2-01 (`event_finish_v383.py:222–232`)**: `one_hop_guard_active = (dst >= 0 and dst < dims.n_radio and vis == (dims.node_mask_all ^ (wp.uint32(1) << wp.uint32(dst))))` cleanly enforces V365's one-hop visited guard while preserving D4-06 DSDV multi-hop forwarding (`route_mode == 2 and ptype == PKT_DATA`) with zero `SimDimsV67` ABI change. `tests/test_v365_optional_one_hop_power.py` **PASSED** live.
- **S2-02 (`events_v67.py:91–99`)**: `else: same_owner = s.frozen[e, r] != wp.uint8(0)` restores frozen backoff resumption for legacy `route_mode != 2` while leaving production `route_mode == 2` 100% untouched. `tests/test_v93_simultaneous_mac.py` **PASSED** live.

### 4. Zero-Drift Dead-Agent Safety — **PASS**
- **`_BatchedLayerNormFP32` (`matd3_benchmarl_fp32.py:235–255`)**: `weight` and `bias` have shape `(K, 1, D)` (dim 0 = `num_nets`), fully compatible with `ZeroDriftMaskedAdamFP32`, per-agent gradient clipping, and per-agent Polyak EMA; normalization is strictly along `dim=-1` with zero cross-agent coupling.
- **`project_active_cont_head_` (`zero_drift_distributional_fp32.py:50–147`)**: Operates strictly on `[:cont_dim]` (leaving discrete routing logits untouched), handles both shared `nn.Linear` and independent 3D batched heads `(K, H, out)` with 2D/3D bias, masks scaling with `eff_scale = torch.where(active, scale, ones)` for exact zero dead-agent drift, and returns a 0-D device `int64` tensor.
- **`_pending_critic_mask` (S2-04 / `T2-19`)**: Registered as a device bool buffer in both `CanonicalMATD3FP32` (`L726–730, L942, L1088–1090`) and `FastMATD3SimbaV2FP32` (`L743–747, L1015, L1121–1123`), OR'd on every critic step, consumed on `update_steps % policy_delay == 0`, and zeroed afterward.
- **`share_critic=False` (S2-03)**: Fixed identically across all 4 learners (`matd3_benchmarl_fp32.py:928–930`, `masac_benchmarl_fp32.py:722–724`, `fast_matd3_simbav2_fp32.py:1002–1003`, `flash_masac_dist_fp32.py:942–943`) using per-agent `w.sum(dim=0).clamp_min(1.0)` summed across independent critics, keeping `share_critic=True` bit-identical and preserving `flash_masac_dist_fp32.py:950`'s `per_agent_dim0=False`.

### 5. Checkpoint Serialization, Vanilla Defaults & Packaging — **PASS (with 1 Subprocess Note)**
- **Vanilla defaults**: Verified live across `MATD3Config()`, `MASACConfig()`, `FastMATD3SimbaV2Config()`, and `FlashMASACDistConfig()` — all new knobs (`use_layer_norm`, `use_obs_norm`, `use_reward_norm`, `small_head_init`, `deterministic_c51`, `actor_head_bound_max=0.0`, `critic_warmup_updates=0`, `pre_tanh_l2_weight=0.0`, `pre_tanh_deadzone_tau=0.0`) default cleanly to exact V398 vanilla behavior.
- **Checkpoint roundtrip & legacy backward compatibility**: Verified live across all 4 learners (both `vanilla` and `q1_layernorm`/`v399_stable` with `share_param=False`), including loading legacy checkpoints missing `_pending_critic_mask` and `head_bound_activation_count` (all passed with exact `torch.equal` tensor parity).
- **`pyproject.toml` (S2-06)**: `pythonpath = [".", "research/zhang_xue/src"]` fixes bare `pytest` collection for all in-process tests (**129/129 in-process tests passed** in `test_baselines_and_replay.py` + `test_unified_e2e_v395.py` + `tests/test_v395_*.py`). Note: the 2 subprocess-spawning tests (`test_5_end_to_end_harness_smoke` and `test_t1_d5_10_no_warp_import_5_named_modules`) still require `PYTHONPATH=.:research/zhang_xue/src` in the shell environment because child `subprocess.run([sys.executable, ...])` calls do not inherit pytest's in-process `sys.path`.

---

## Pass 2 Re-Verification Addendum

- **Updated Final Verdict**: **PASS** (both blocking defects resolved and verified live)
- **Defect 1 Verified Resolved (`baselines_clean/test_v399_antisat_and_fixes.py:220–224`)**: `test_s2_05_cpu_world_skips_redundant_read_obs` now accepts `bool(done.detach().numpy().any())` and asserts `reset_obs = next_obs`.
- **Defect 2 Verified Resolved (`baselines_clean/unified_e2e_train_eval_2xt4.py:906–935`)**:
  - `build_agent` for `matd3` now only passes `pre_tanh_l2_weight` when `float(matd3_pre_tanh_l2) > 0.0 or q1_preset != "q1_layernorm"`, preserving `_MATD3_PRESET_DEFAULTS["q1_layernorm"]["pre_tanh_l2_weight"] = 1e-3`.
  - `build_agent` now passes `num_envs=int(num_envs)` for both `matd3` (`L911–912`) and `masac` (`L927–928`).
  - New regression test `test_build_agent_q1_layernorm_preserves_pre_tanh_l2_and_num_envs` (`L507–543`) covers both `matd3` and `masac`.
- **Live Test Result**: `PYTHONPATH=.:research/zhang_xue/src pytest -q baselines_clean/test_v399_antisat_and_fixes.py` → **14 passed, 0 failed** (7.08s).
