# V168 — Independent V167 full-scenario audit, original UavNetSim and NVIDIA Warp CUDA

Download the complete ZIP: [V168 full project source + 54 issue records + SimPy/CUDA test logs + V166 to V160 and original V167 histories](UAV_V168_FINAL_V167_INDEPENDENT_CONFLICT_AUDIT_FULL_SOURCE_GPU_SIMPY_LOGS_20261130.zip).

Source: experiment/v168-independent-v167-conflict-audit-20261130 at f6d400cb4ddbf55ded4301f3dc8cac9a8f9a9a81. Six frozen baseline source/config files preserve original SHA256. Original UavNetSim-v2 pinned to c2703f24eb58cdb557a5f67ded5c7b0368a964ed.

V167 fixes N001–N006 passed 38 targeted tests, but complete repository tests found four failures: train source 513 lines > 500 limit (two tests) and stale source hash manifest (two tests). V168 fixes source architecture and manifest (N008/N009), plus N007: validated nonnegative seeds alias after int32 kernel truncation, and extreme finite RF dB overflows converting to linear. No frozen physics/YAML/learner changes.

All V168 checks: full Ubuntu suite twice and cold extracted source (without Git) once: 1023 passed, 0 failed, 34 skipped, 203 subtests passed each; root707 + research144 source checksum PASS, policy709 files zero violations. Real RTX3060 E4096×1000 frozen scene 0 safety failures/0 overflow/0 nonfinite, identical V166 data except elapsed time; three different E1024×1000 adverse stress modes PASS. Actual CUDA MATD3/MASAC two critic updates and 4 heldout episodes each PASS; actual CUDA heldout sticky overflow fault injection stopped immediately. Nine original pinned UavNetSim SimPy source controlled/full trace runs all exit0.

54 report entries = 45 legacy model/science/ops findings from V166 + 6 actual V167 code defects + 3 new V168 confirmed issues, overlapping, NOT 54 distinct currently open software bugs. Do not claim event-exact UavNetSim port, full IEEE PHY compliance, measured field fidelity, formal safety proof, or 2000episode/5seed learned convergence. The Pilot was not started.

Read [Vietnamese final report](V168_FINAL_SCENARIO_SIGNOFF_ROOTCAUSES_VI.md), [54 detailed root causes](V168_54_ISSUE_REGISTER_DETAILED_VI.md), [machine gate](V168_MACHINE_FINAL_GATE.json), [cold extraction proof](V168_COLD_EXTRACT_VERIFIED.json), and [reproduction](V168_STEP_BY_STEP_REPRODUCE.md). Every ZIP member is individually SHA256 verified in ZIP_MEMBER_SHA256.json and outer ZIP in the adjacent .zip.sha256.
