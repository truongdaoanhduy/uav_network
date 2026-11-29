# UAV V161 — Final scenario audit and training-path gates

Full reproducible source, logs and prior V160 release: **UAV_V161_FINAL_SCENARIO_TRAINING_VALIDATION_AUDIT_FULL_CODE_LOGS_20261129.zip**. The adjacent ZIP SHA256 text file verifies the complete archive. Its internal `ZIP_MEMBER_SHA256.json` verifies individual members. Includes **669 Git-tracked source files**, **86 evidence artifacts**, **5 reports**, and the original **990-item V160 ZIP**.

**Immutable V157/V160 frozen tag:** [scenario-v157-v160-frozen-20261129](https://github.com/truongdaoanhduy/uav_network/tree/scenario-v157-v160-frozen-20261129) at commit `2becd5ebfc2b7804abf0c6807faf22cdd0f2600f`.

**V161 source branch:** [experiment/v161-validation-stream-actor2-gate-20261129](https://github.com/truongdaoanhduy/uav_network/tree/experiment/v161-validation-stream-actor2-gate-20261129) at commit `9f1628e276703808a94f8bffbc173fa1c8c0f896`.

## Proven results

- Three complete pytest runs including one cold ZIP extraction **919 passed, 34 skipped, 203 subtests passed, 0 failed**, with 0 source policy violations and all tracked source SHA manifests verified.
- RTX3060 NVIDIA Warp parallel environment **E4096 × 1000 steps, seed46**, PASS, 0 safety failure, 0 queue overflow, 0 NaN and reward sum exact; source V160/V161 outputs identical except timing across 20 non-timing fields.
- Both masked MATD3 and MASAC: real actor→GPU Warp→optimizer 2 updates PASS, MATD3 delayed actor & Polyak target PASS; held-out 8 full episodes per alg on non-default CUDA stream PASS.
- E1024 / B2048 / R500k CPU FP32 replay microbench PASS (2 optimizer updates, 3072 transitions); **not** a full buffer saturation or full training episode.
- CPU seed44 patrol×2, seed45 stationary, seed47 aggressive PASS; battery depletion at step981 in stationary scenario.

## Code fixes

- Explicit borrowed Torch CUDA stream in held-out evaluator.
- Reject unsupported direct GPU Params `enable_tp_unlatch=True`.
- Add actual second-update GPU tests of MATD3 actor and Polyak.
- Opt-in gradient L2 telemetry in `forensic.optimizer.jsonl`, without changing optimizer.

## Known limitations

**This release does not claim** upstream SimPy UavNetSim-v1 packet-event parity, RF 12dB/building field calibration, DS conditional-independence evidence, full replay saturation or long multi-seed RL training convergence. CPU vs Warp E2E pending policy differs by design; the V157 frozen scenario and canonical learner were not modified. No added learned communications actions.

Read the full Vietnamese report `V161_FINAL_AUDIT_AND_TRAINING_GATES_VI.md`, raw machine-gate `V161_MACHINE_VERIFICATION.json`, cold-extract `V161_COLD_EXTRACT_VERIFIED.json`, and exact commands `V161_REPRODUCIBILITY_COMMANDS.md`.
