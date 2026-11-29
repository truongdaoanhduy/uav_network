# V166 FINAL — 45 Root-Cause Scenario Conflicts, Original UavNetSim-v2 & Real Warp CUDA Tests

Download the entire verified full source, research, evidence, historical source and run logs in [the V166 final ZIP](UAV_V166_FINAL_ALL_SCENARIO_CONFLICTS_ROOTCAUSE_FULL_SOURCE_GPU_LOGS_20261130.zip). SHA256 is in the adjacent .zip.sha256; ZIP_MEMBER_SHA256.json checks all 910 data members.

Source V166: experiment/v166-final-scenario-conflict-audit-20261130 commit 322dd5208b9d5fbd05ac479d28c7ae27ad89b939. Original UavNetSim-v2 source pin: c2703f24eb58cdb557a5f67ded5c7b0368a964ed. Frozen scenario tag scenario-v157-v160-frozen-20261129 SHA 2becd5ebfc2b7804abf0c6807faf22cdd0f2600f.

**45 findings != 45 confirmed software bugs.** V166 fixes 3 actual defects (NaN/Inf CCA/SINR validation, strict braking bool validation, active V147/V149 learner SHA pinning); 2 other low-level/entrypoint risks are mitigated by the official V157 launcher. 40 others are documented modeling, original upstream packet-event divergences, safety assumptions, training statistics, resource, or validation issues. The report distinguishes evidence vs hypothetical model science.

**Verified actual execution**: Ubuntu full repository pytest x2 and independent cold ZIP source pytest x1 each **970 passed, 34 skipped, 203 subtests passed, 0 failed**. SHA manifests root704 + research144 PASS, policy706 source files zero violations, compileall PASS, zip-member SHA individual checks PASS. Real Vast RTX3060 E1024x1000 x3 adversarial motion controls PASS with zero physical safety failures/overflow/nonfinite; E4096x1000 frozen V157 baseline PASS in 51.677s with all non-time fields identical to V165; MATD3 and MASAC actual Warp CUDA two-optimizer update plus heldout smoke PASS.

Included: all 706 tracked project source files, 126 MIT-licensed original UavNetSim-v2 source/text files plus SHA manifest for all 173 original tracked files, 45-issue machine readable JSON & CSV and source-indexed detailed report, code diff, prepatch FAIL and postpatch PASS logs, original Vast GPU log/JSON/host identity, 3 full pytest runs including cold extraction, entire V165 previous-history ZIP which itself contains V163, V162, V161, V160 full source/logs and original upstream direct SimPy case evidence.

**GO** to run a separately funded long pilot under frozen motion-only XY2 scenario; **NOT** a proof of 100% no possible bugs, full exact UavNetSim packet parity, field-measured radio/sensor/energy validity, or statistically robust MARL policy convergence. A 2000–3000 episode pilot and five-seed 20K training were not run in this release.

Read V166_CHOT_KICH_BAN_KIEM_TOAN_TOAN_DIEN_VI.md (Vietnamese), V166_45_ISSUE_REGISTER_DETAILED_VI.md and V166_MACHINE_FINAL_GATE.json first. Technical issue details, source line, per-file SHA, root cause, impact, remedy, evidence and status are all in the 45-item register.
