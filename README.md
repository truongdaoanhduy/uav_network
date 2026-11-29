# V160 — UAV scenario audit, complete code, verified logs and fixes

**Release date:** November 29, 2026. **Source:** [V160 branch](https://github.com/truongdaoanhduy/uav_network/tree/experiment/v160-final-scenario-deep-audit-20261129) commit `2becd5ebfc2b7804abf0c6807faf22cdd0f2600f`.

### Download
`UAV_V160_SCENARIO_FULL_SOURCE_CODE_LOGS_ROOTCAUSES_PROOF_20261129.zip` — complete **664 tracked source files**, 298 evidence artifacts, 25 reports, and its cryptographically verified `ZIP_MEMBER_SHA256.json`. The adjacent `.zip.sha256` file contains the checksum for the entire archive.

**Proof:** two separate full pytest runs **914 passed, 34 skipped, 203 subtests passed, 0 failed**, and a third full pytest run **after extracting an archive to a new directory without .git**, likewise PASS. Clean NVIDIA RTX 3060 Warp E4096×1000 (seed 46) PASS with 0 safety-failed worlds, 0 queue overflow, 0 NaN reward and exact reward ledger. Masked MATD3/V147 and MASAC/V149 each passed one actual CUDA actor-action-world-optimizer update. CPU scenario multi-seed PASS. The V157 scenario and canonical learner SHA256 did not change.

**Limits:** Tests don't prove complete upstream SimPy/UavNetSim event-by-event network parity; the CPU stop-and-wait parity experiment is **opt-in and OFF by default** to preserve the frozen V157 scientific baseline. No official multi-seed long-term RL training was performed. The report explicitly identifies other open risks and scientific assumptions.

### Read first
1. `V160_SCENARIO_AUDIT_ROOTCAUSES_VI.md` — Vietnamese full root cause analysis, tests before/after and future methodological limits.
2. `V160_FINAL_VERIFICATION.json` — machine-verifiable test matrix and hashes.
3. `V160_COLD_EXTRACT_VERIFIED.json` — independent full pytest after extraction without Git.
4. `V160_EFFECTIVE_V157_SCENARIO.json` — complete loaded config, including reward defaults and physical/energy formulas.
5. `V160_REPRODUCE_VI.md` — exact CPU/GPU test commands.
6. `V160_FROM_V158_COMPLETE_SOURCE_DIFF.patch` — full diff from previously frozen V158, not normalized for whitespace.
