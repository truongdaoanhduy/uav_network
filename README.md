# V165 Final — Original UavNetSim-v2 upstream SimPy TTL audit + CUDA/Warp opt-in capture ablation

**Primary complete deliverable:** [UAV_V165_WARP_CAPTURE_OPTIN_ORIGINAL_UAVNETSIM_FINAL_FULL_CODE_LOGS_20261130.zip](UAV_V165_WARP_CAPTURE_OPTIN_ORIGINAL_UAVNETSIM_FINAL_FULL_CODE_LOGS_20261130.zip). Use the adjacent .zip.sha256 and internal ZIP_MEMBER_SHA256.json to verify the entire release and each member.

**Source branch:** experiment/v165-capture-opt-in-upstream-parity-20261130, commit f8f67a50a92e925548481e61a80d209c94abbabc.
**Original upstream UavNetSim source:** https://github.com/Zihao-Felix-Zhou/UavNetSim, commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed.
**Immutable frozen baseline:** scenario-v157-v160-frozen-20261129, commit 2becd5ebfc2b7804abf0c6807faf22cdd0f2600f.

## Exact verified deliverable inventory

The ZIP contains 704 complete Git-tracked project files, 126 permissively MIT-licensed original upstream UavNetSim textual source files (complete source hash listing for all 173 upstream Git-tracked entries), original SimPy fixed-traffic packet-event traces and 2/3/4/6/7/8-node TTL matrix, 8 Warp CUDA/CPU case traces, three real RTX3060 E4096x1000 stress suites, MATD3/MASAC two-update/heldout smoke, two complete Ubuntu pytest runs, a third complete cold-extracted ZIP pytest suite, complete code diff from V163, reproducibility command runbook, fail-closed machine verification scripts, and a complete nested V163 historical ZIP (which contains full V162, V161, V160 releases).

**Verification:** two full source test runs and a cold ZIP test all return **952 passed, 34 skipped, 203 subtests passed, 0 failed**; root702 + research144 SHA source checks PASS; project policy 704 files zero violations; compiled source PASS.

**Real NVIDIA RTX3060:** eight packet trace scenarios match full Warp CPU output; E4096 x 1000 steps implicit frozen capture-OFF 51.516s PASS, capture OFF 51.727s PASS, capture ON 51.584s PASS, all zero safety violations, event overflow, nonfinite rewards or reward ledger error. The implicit-OFF V165 outputs are exactly equal to original V163 non-timing results with the same scenario and seed. Capture ON measurably reduces MAC retries and drops under one fixed-policy trajectory; this is **not** evidence of learned policy improvement or real-world wireless fidelity.

**Original upstream UavNetSim SimPy direct test:** its Packet.__ttl increases on every MAC retry and Drone.receive drops after n_drones+1; varying silent node count shows this causes 3 TTL drops with 2 radios but **0** with 6 or 7 radios for a single-hop 5-transmission scenario. Strongest simultaneous signal in the isolated original SimPy test is captured; V165 custom Warp only emulates this when explicitly enabled via same-slot strongest SINR and does not claim full upstream equality.

**Verdict:** GO to run motion-only frozen XY2 multi-agent RL pilot; separately validated opt-in capture ablation. NO-GO to claim exact UavNetSim-v2 packet-event parity, certified 802.11 PHY, field calibrated channel, no untested bugs, or convergence after long training. The 2000–3000 episode pilot and 5-seed 20K training have **NOT** been executed in this release.

See V165_SCIENTIFIC_FINAL_AUDIT_AND_V164_CRITIQUE_VI.md and V165_UPDATED_V164_SIGNOFF_AND_SCENARIO_LOCK_VI.md for nuanced code-level conclusions, Q1/A* references and scientific limitations. Original V164 user 5-file ZIP was SHA-verified separately; this release includes its audit, not that upload binary.
