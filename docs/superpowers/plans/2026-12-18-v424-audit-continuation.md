# V424 audit continuation implementation plan

> **For agentic workers:** Execute with superpowers:executing-plans; fresh whole-branch review dispatched.

**Goal:** Verify the 44 reported findings against real V423 code, complete authorized technical fixes and the paired XY experiment.
**Architecture:** Preserve the frozen running GPU study; develop corrections in the existing dedicated V424 branch and verify them before further studies.
**Tech Stack:** PyTorch FP32, NVIDIA Warp 1.20.1, pytest, existing telemetry and replay.
**Spec:** Owner's 18 Dec 2026 instructions plus the supplied V423 audit archive.

## Global Constraints
- Battery 220000 J; requested replay 1000000.
- V424 hard wall 0..1000 m; DS zhang_max; compare radial_tanh and legacy_projected MATD3.
- Retain pre-Tanh=0, eta=0, PHY1s, reward/obs normalization off, debit/refund off unless owner chooses otherwise.
- Preserve V420/V419/V418/V417 locks; never reseal immutable ancestry.
- Do not change running Vast source_xy_study or mislabel reduced smoke as production.

## Review Focus
- Actual replay allocation versus requested capacity and full-session boundaries.
- Checkpoint mapping identity, optimizer state, target counters and rejected malformed inputs.
- Production and smoke warmup/learning budgets and strict telemetry for overflow.
- Evaluation BN buffer identity, paired maps, selection before heldout and world hooks.
- SIGTERM/resume fidelity and preserving evidence on delivery failure.

### Task 1: Recover and verify prior work
Files: existing V424 code/tests; external CPU logs.
- [x] Locate exact branch, frozen GPU source, experiment PID and metadata.
- [x] Run scenario-lock verification and all V424 tests.
- [x] Install requirements/test_full.txt and use the historical baseline src path for full test collection.
Expected: honest counts, all remaining failures named.

### Task 2: Adjudicate audit claims
Files: docs/v424_audit_continuation/verification.json and report.
- [x] Read each affected implementation and existing regression.
- [x] Record confirmed defect / scientific decision / inapplicable path / unsupported causal claim.
- [x] For technical defects add reproduction before the smallest correction, then relevant regressions.

### Task 3: Fresh review corrections
Files: as determined by concrete reviewer findings.
- [x] Review each finding against current code and user contract.
- [x] Reproduce Important/Critical defects before changes.
- [x] Apply minimal fixes and rerun affected tests.
Expected: findings resolved with evidence or explicitly recorded limitations.

### Task 4: XY evidence and delivery
Files: frozen GPU comparison outputs and persistent deliverable.
- [x] Check progress without altering source or other workloads.
- [ ] Compare identical budgets and held-out seeds; do not infer convergence from smoke.
- [ ] Save reviewed patch, reports, exact tests/logs and outstanding decisions to Library.
Expected: recommendation supported by evidence, incomplete runs clearly marked.
