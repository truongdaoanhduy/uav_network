# V162 — Final UAV scenario sign-off, upstream UavNetSim comparison, Warp/Torch stream fix

**Download:** `UAV_V162_FINAL_UAV_SCENARIO_SOURCE_UPSTREAM_PARITY_LOGS_20261129.zip` and verify SHA256 in the accompanying `.zip.sha256` file. ZIP includes **670 tracked source files**, **89 evidence files**, **6 reports** and **the complete V161 release ZIP containing V160 source+logs**, with per-member hashes in `ZIP_MEMBER_SHA256.json`.

- Frozen V157/V160 scenario: [scenario-v157-v160-frozen-20261129](https://github.com/truongdaoanhduy/uav_network/tree/scenario-v157-v160-frozen-20261129) at `2becd5ebfc2b7804abf0c6807faf22cdd0f2600f`.
- V162 tested source: [experiment/v162-upstream-parity-heldout-init-20261129](https://github.com/truongdaoanhduy/uav_network/tree/experiment/v162-upstream-parity-heldout-init-20261129) at `e7bdc2ddcf3282da9a544a80d7455f4b23c16a4a`.
- Upstream UavNetSim v2.0.0 pinned source `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.

## Verified results

- Two full source pytest runs + one fresh no-Git cold-extract full run: each **922 passed, 34 skipped, 203 subtests passed, 0 failed**.
- CUDA RTX3060 Warp E4096 × 1000, seed46: **PASS 52.257 s**, 0 safety failure/overflow/nonfinite reward, reward accounting sum error 0; **20 of 20 non-timing output fields identical** to V161 same-seed run.
- CUDA MATD3 and MASAC **2 optimizer updates, actor+target, 8 held-out episodes each under nondefault PyTorch stream PASS**.
- CPU seed44 patrol twice, seed45 stationary and seed47 aggressive **4/4 PASS**.
- Three GPU MAC cleanroom DES comparison cases (2,4,6 nodes) **PASS**; **not upstream UavNetSim SimPy packet-level parity**.
- Manifest **668 root + 144 research** PASS, project policy **670 files/0 violations**, V157 YAML SHA and canonical learner SHA byte-identical.
- V162 micro-patch applies Torch-owned CUDA scoped stream to evaluator initialization. Prior V161 static test fixed to AST call-checking to avoid comment false-positive. Preserved original failed logs.
- Original V162 signoff report incorrectly wrote 1024-byte upstream DATA duration **4.328 microseconds**. True frame duration **4328 microseconds = 4.328 milliseconds**. Noise power equivalent within floating tolerance but not bit-exact.

## Scientific limitations

This signoff is scoped to the frozen motion-only XY2 MARL simulator (DS evidence map, 6 UAV, 1km², 15 static targets, energy180kJ, fixed TX0.1W). It **does not** prove upstream SimPy UavNetSim packet-event parity, realistic channel calibration, conditional independence of repeated DS evidence, full 500k replay saturation or multi-seed RL convergence. The long Pilot is **not** run as part of this audit.

Read `V162_FINAL_SCENARIO_UPSTREAM_AUDIT_VI.md`, `V162_MACHINE_VERIFICATION.json`, `V162_COLD_EXTRACT_VERIFIED.json`, `V162_DIRECT_UPSTREAM_SOURCE_COMPARISON.json`, and `V162_REPRODUCE_STEP_BY_STEP.md`.
