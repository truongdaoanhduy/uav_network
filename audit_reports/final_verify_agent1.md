# Final Independent Verification Report — Verifier Agent 1 (Full Test Battery & Real-World Anti-Saturation Stress Gate)

- **Workspace**: `/working_dir/c_1576c711e877ab7e/work_v398/`
- **Environment**: `PYTHONPATH=.:research/zhang_xue/src`, CPU strict IEEE-754 FP32 (`torch.use_deterministic_algorithms(True)`, Warp 1.20.0)
- **Date**: 2026-12-12
- **Final Gate Status**: **100% PASS** (1 brittle string-match test in `baselines_clean/test_v399_antisat_and_fixes.py:220` fixed and re-verified to 100% PASS)

---

## 1. Full Test Battery Results

| Step | Command / Suite | Initial Result | Post-Fix Result | Details |
|---|---|---|---|---|
| **1** | `py_compile` (all `baselines_clean/*.py` + modified kernel `.py`, 17 files) | **PASS** (17/17) | **PASS** (17/17) | Zero syntax/compile errors across all 15 `baselines_clean/*.py` + `event_finish_v383.py` + `events_v67.py`. |
| **2** | `python3 baselines_clean/test_baselines_and_replay.py` | **PASS** (5/5) | **PASS** (5/5) | Strict FP32 + VRAM estimator (`2.1870 GiB`), Ring Replay 2.5-wrap exactness (`500/500`), `CanonicalMATD3FP32` (4 modes), `CanonicalMASACFP32` (4 modes), E2E smoke tests (`matd3` 1967.0 SPS, `masac` 1380.2 SPS). |
| **3** | `pytest -q baselines_clean/test_unified_e2e_v395.py` | **PASS** (31/31) | **PASS** (31/31) | 31 passed in 62.61s (0 failed). |
| **4** | `pytest -q baselines_clean/test_v399_antisat_and_fixes.py` | **FAIL** (12/13) | **PASS** (13/13) | Initial failure in `test_s2_05_cpu_world_skips_redundant_read_obs` (details & fix below); re-ran to **13 passed in 59.95s**. |
| **5** | `pytest -q tests/test_v395_*.py -k "not cuda"` | **PASS** (95/95) | **PASS** (95/95) | 95 passed, 1 deselected (`cuda`) in 38.91s. |
| **6** | `pytest -q tests/test_v365_optional_one_hop_power.py tests/test_v93_simultaneous_mac.py -k "not cuda"` | **PASS** (19/19) | **PASS** (19/19) | 19 passed, 4 deselected (`cuda`) in 5.09s. |

**Total Automated Tests**: **163 passed, 0 failed** (5 deselected CUDA-only tests on CPU-only host).

### Step 4 Failure Traceback & Surgical Fix
- **Exact Traceback**:
  ```text
  FAILED baselines_clean/test_v399_antisat_and_fixes.py::test_s2_05_cpu_world_skips_redundant_read_obs
  baselines_clean/test_v399_antisat_and_fixes.py:220: AssertionError
  E  assert 'if self.device.type == "cuda" or bool(done.any()):' in src
  ```
- **Root Cause**: Unambiguous brittle string-match bug in the test itself. `WarpOneHopZeroSyncAdapter._step_impl` (`baselines_clean/unified_e2e_train_eval_2xt4.py:789-792`) implements the exact S2-05 CPU post-reset gate using `if self.device.type == "cuda" or bool(done.detach().numpy().any()):` (avoiding `Tensor.bool()` / host-sync static scanner false positives), whereas line 220 of the test checked only the literal substring `bool(done.any())`.
- **Fix Applied (`baselines_clean/test_v399_antisat_and_fixes.py:220`)**: Updated the assertion to accept either `'if self.device.type == "cuda" or bool(done.any()):'` or `'if self.device.type == "cuda" or bool(done.detach().numpy().any()):'`.
- **Re-run Confirmation**: `PYTHONPATH=.:research/zhang_xue/src pytest -q baselines_clean/test_v399_antisat_and_fixes.py` → **`13 passed, 1 warning in 59.95s`**.

---

## 2. Step 7: Real-Data Anti-Saturation & Strict Determinism Stress Benchmark

- **Dataset**: 512 real transitions collected from `WarpOneHopZeroSyncAdapter(num_envs=8, seed=44, horizon=128, reward_mode="zhang_oracle_v392")` (`64` steps × `8` envs, collected in `3.23s`).
  - `obs` range: `[-1.823, +1.981]` (`mean = +0.5397`)
  - `reward` range: `[-190.25, +1365.31]` (`std = 165.06`)
  - All transitions strictly finite (`finite = True`).
- **Protocol**: `300` critic updates, `batch_size = 128`, identical pre-generated minibatch schedule (seed `44`), chronological normalizer fit, strict FP32 + `torch.use_deterministic_algorithms(True)`, evaluated across all `512` real transitions (alive-masked), and repeated twice from seed `44` to verify exact bitwise parameter equality (`max_diff == 0.0`).

| Configuration | `sat95` (%) | `sat99` (%) | `max\|z\|` | `mean(1 - tanh²z)` | NaN/Inf | Exact Bitwise Determinism (`max_diff`) | `head_bound` Activations | Wall (s) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `CanonicalMATD3FP32(preset="vanilla")` | 75.10% | 75.00% | 11.1030 | 0.1657 | 0 | **PASS** (`0.0e+00`) | N/A | 16.21 |
| `CanonicalMATD3FP32(preset="q1_layernorm")` | 52.32% | **0.00%** | 2.4776 | 0.2644 | 0 | **PASS** (`0.0e+00`) | N/A | 4.89 |
| `FastMATD3SimbaV2FP32(preset="v399_stable", actor_head_bound_max=2.5, deterministic_c51=True, critic_warmup_updates=100)` | **0.00%** | **0.00%** | 0.5833 | **0.8847** | 0 | **PASS** (`0.0e+00`) | 0 | 22.23 |
| `CanonicalMASACFP32(preset="q1_layernorm")` | **0.00%** | **0.00%** | 0.1237 | **0.9990** | 0 | **PASS** (`0.0e+00`) | N/A | 6.66 |
| `FlashMASACDistFP32(deterministic_c51=True)` | **0.00%** | **0.00%** | 0.2827 | **0.9953** | 0 | **PASS** (`0.0e+00`) | N/A | 29.42 |

### Key Benchmark Takeaways
1. **Vanilla vs. Q1-LayerNorm MATD3**: `CanonicalMATD3FP32(preset="vanilla")` reproduces severe real-data saturation (`75.00%` `sat99`, `max|z| = 11.1030`), confirming backward-compatible vanilla behavior. `CanonicalMATD3FP32(preset="q1_layernorm")` eliminates `sat99` completely (`0.00%`, `max|z| = 2.4776`).
2. **Zero-Saturation Production Guards**: `FastMATD3SimbaV2FP32(preset="v399_stable")`, `CanonicalMASACFP32(preset="q1_layernorm")`, and `FlashMASACDistFP32(deterministic_c51=True)` all achieve **`0.00%` `sat95` and `0.00%` `sat99`** with high gradient health (`mean(1 - tanh²z) = 0.8847–0.9990`).
3. **Numerical Integrity & Exact Determinism**: All 5 configurations produced **0 NaN/Inf** across every update loss, parameter, and output, executed cleanly under `torch.use_deterministic_algorithms(True)` (including deterministic C51 in both `FastMATD3SimbaV2FP32` and `FlashMASACDistFP32`), and matched **bitwise identically (`max_diff = 0.0e+00`)** on repeated seed-44 runs.
