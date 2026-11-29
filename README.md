# V158 — Scenario-first reproducible UAV network E2E audit (2026-11-29)

**Source and provenance:** [V158 source branch](https://github.com/truongdaoanhduy/uav_network/tree/experiment/v158-final-scenario-cold-e2e-20261129) at `0496e2b38f01bc6153b25c7d2f3e727b6618123a`.

**Main downloadable ZIP:** `UAV_V158_FINAL_SCENARIO_SOURCE_LOGS_ROOTCAUSE_20261129.zip`. The ZIP includes 659 tracked source files, five full CPU scenario episodes, four full CUDA Warp 1,000-step runs (including E4096), two CPU–Warp scoped G05 seeds, MAC clean-room DES comparisons, all original and corrected pytest logs, root-cause documentation, effective config audit, original failure evidence, and an internal full-member SHA256 manifest. Its checksum is in the adjacent `.zip.sha256` file.

**Tests:** 893 passed, 0 failed, 34 skipped, 202 subtests; repeated twice in source and once after extracting the release ZIP to a clean directory without Git. Historical first test failure and false-positive check are preserved separately.

**Scientific limits:** This is a scoped simulated-environment freeze, not a proof of original SimPy/UavNetSim event-by-event equivalence or RL policy convergence. CUDA regression tests skipped on local CPU are not magically passed. No new MATD3/MASAC training was started; the user's running Vast training was left untouched.

Read `V158_ROOT_CAUSES_VI.md`, `V158_COLD_EXTRACT_VERIFIED.json`, `V158_FINAL_VERIFICATION.json`, and `V158_REPRODUCE.md`.
