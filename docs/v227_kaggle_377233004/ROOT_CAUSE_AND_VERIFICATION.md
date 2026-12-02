# V227 — Kaggle 377233004 (V196 fixed-profile check incorrectly rejects V200 full FP32)

**User-provided traceback:** Kaggle version `377233004`, notebook stage In[5]/`launcher.disk_preflight(args)` -> `scripts/gpu/v176_deferred_launch.py:264` -> `scripts/gpu/v173_canonical_baseline_launch.py:218`, `ValueError: V196 fast T4x2 experimental replay budget mismatch`.

## Root cause

V176/V200 launcher explicitly accepts the vetted `--v200-flex-baseline` profile `E=1024, B=2048, U=4, R=524288, seed44, 20000 episodes, FP32 replay` with T4×2 (`cuda:0` world; `cuda:1` learner/replay). V173's OLD V196 cold preflight still hardcoded `expected_replay = 1024000` for every dual-GPU profile, even when `v200_flex_baseline=True`. Hence the notebook never reached GPU training. This is a **cross-version configuration validation mismatch**, not a CUDA OOM and not the earlier V226 `pip check` issue.

## Fix and invariants

- `scripts/gpu/v173_canonical_baseline_launch.py` checks the V200 opt-in E/B/U/R/learning-starts/snapshot-stride **with the same** `validate_budget` as the V200 launcher; no bypass. Legacy V196 fixed `R1024000` and V197 single `R524288` remain strictly enforced when V200 is not selected.
- V200 allowed E/B variants, previously rejected by older preflight E1024/E4096 guard, are now validated via V200's bounded matrix. `v200_flex_baseline` without fast CUDA is still rejected.
- The actual V176 GPU+disk preflight remains in place, including `cuda:1` free VRAM check for **FP32** replay and ~4GiB reserve. Invalid replay sizes, incompatible UTD and insufficient VRAM are still refused.
- MATD3 learner `canonical_continuous.py`, V157 scenario, rewards, action XY, train/eval/test selection and FP32 have not been changed. Kaggle runner still pins those SHA256 hashes.
- V227 notebook preserves 20k episodes, 2×T4 4096-world GPU pool / grouped checkpoint100, paired Val100, held-out best Test1000, W&B/HF tracking.

## Verification evidence (Vast RTX3060, 2026-12-02)

- Executed `pytest` covering V173/V176/V184/V193/V196/V197/V200/V212/V225/V226/V227: **155 passed, 2 skipped**; skips are expected test conditions, not the V227 gate.
- Explicit `test_real_v176_disk_preflight_two_t4_mocked_device_only` uses actual V176 `disk_preflight` + frozen checks + VRAM calculation; **only** simulates unavailable second physical GPU and its memory data. The real Kaggle 2×T4 run is *not* claimed to have completed.
- `test_v200_preflight_entire_vetted_env_matrix_remains_consistent` covers E512, E1024, E2048 accepted by the opted-in V200 matrix. Legacy replay guard and bad budget rejection still verified.
- V226 dependency gate remains intact, including exact project versions and imports instead of global fatal `pip check`.
- Fresh Kaggle V227 notebook generated using pinned Git SHA from this dedicated experiment branch; notebook cells syntax/`nbformat` validated. A real Kaggle T4×2 session with credentials is required to confirm Train20K → GPU0+GPU1 pool → paired Val100 → Test1000.

Original broken version: https://www.kaggle.com/code/ewklfjala/notebook7f42766ffc?scriptVersionId=377233004
