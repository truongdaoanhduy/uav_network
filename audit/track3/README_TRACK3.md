# Track3 audit evidence index

1. `TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md` — 10 limits, full why and paths.
2. `RED_REFERENCE_REPLAY_CPU.log` (5 FAIL), `GREEN_REPLAY_STAGE1_CPU.log` (5 PASS), `REFERENCE_5_CONTRACTS_UPDATED_CPU.log` (5 PASS).
3. `RED_RUNNER_CPU.log`, `GREEN_RUNNER_STAGE1_CPU.log`, `RED_REWARD_SEMANTICS_CPU.log`, `GREEN_V394_REWARD_CPU.log`.
4. `REAL_NEIGHBOR82_MATD3_CPU_SMOKE_FINAL.log`, `REAL_NEIGHBOR82_MASAC_CPU_CHECKPOINT.log`.
5. `FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json` exact shape estimates; NOT CUDA VRAM measurement.
6. `TERMINAL_PDR_BEFORE_TRACK3.json` and `TERMINAL_PDR_AFTER_TRACK3.json`, baseline-controlled stationary 24/24.
7. `FINAL_TRACK1_PLUS_TRACK3_SELECTED_CPU_REGRESSION.log` **458 PASS, 144 subtests**.
8. `TRACK1_GPU_GATE_CPU_SMOKE_RECHECK.log` confirms no CUDA parity.
9. `reference_input/` preserves original user ZIP, Track3 adjudication, replay/trainer/test.
10. `notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb` full 13-cell notebook.
