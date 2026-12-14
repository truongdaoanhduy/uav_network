# Scenario freeze V417 implementation plan

> For agentic workers: execute tasks in order with systematic debugging and verification-before-completion. The user authorized completing this work in the current session.

**Goal:** Close the scenario/end-to-end contract and retire obsolete tests with a case-by-case record.

**Architecture:** Preserve V416 environment and algorithms unless a retained behavioral test proves a defect. Migrate applicable fixtures, delete obsolete test definitions, and protect the scenario with a source/configuration checksum gate.

**Tech stack:** Python, pytest, PyTorch2.7.1, Warp1.18, Sandbox CPU, Vast RTX3060.

**Spec:** `docs/V416_BASELINE_CLOSURE_VI.md` and the user's V417 continuation request.

## Global constraints

- MATD3/MASAC only; seed44; 91D; XY plus learned HELLO/DATA/ACK capped at0.1W; eta0.
- Frozen-position PHY per1s, no-shield soft penalties, energy preflight, existing15/10/3 scene.
- Do not change algorithm losses/optimizers or address policy convergence.
- Preserve imported helpers. No new skips, xfails or collection exclusions to conceal failure.
- Keep generated evidence outside Git. Record every retired failure and its reason/replacement.

## Review focus

- Account for all parameter cases sharing a removed test definition.
- Handle imported test aliases and dependencies without breaking retained tests.
- Update stale packet/RF/reward fixtures rather than changing current runtime semantics.
- Detect changed/missing/added scenario source while allowing algorithm edits.
- Execute the full collection; distinguish testcase nodes from runtime subtests.

## Tasks

- [ ] Map280 V416 failures to retain/migrate or retire, with replacement guards.
- [ ] Verify retained fixtures; retire obsolete assertions; verify collection/import integrity.
- [ ] Add scenario lock/checker and CI verification; test drift and permitted learner edits.
- [ ] Run complete CPU groups, baseline CUDA, and real training/evaluation/checkpoint/resume on Vast.
- [ ] Verify source/algorithm fingerprints, commit, and deliver code plus evidence.
