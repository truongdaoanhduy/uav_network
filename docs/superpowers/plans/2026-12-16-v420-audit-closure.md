# V420 audit closure implementation plan

Goal: Independently adjudicate all 73 findings against latest V419 2ab423f, finish inherited V420 changes, and deliver reproducible source and evidence.
Architecture: Keep the existing dedicated V420 branch. Finish each domain using reproduction, minimal fix and regression before proceeding. Preserve historical V417/V418/V419 lock bytes and publish a new V420 lock.
Tech stack: Python, PyTorch 2.7.1 FP32, Warp 1.18.0, pytest, W&B and Hugging Face.
Spec: Uploaded V419_FULL_AUDIT_AND_ROOT_CAUSE_FIXES.zip; user baseline decisions in AGENTS.md.

## Global constraints
- MATD3/MASAC only; seed 44; 91D actor; XY plus 3 learned RF heads, each at most 0.1W; eta=0; fixed-position PHY per 1s tick.
- No credentials in source, evidence or archives.
- Never infer bug severity or successful validation from the audit's labels.
- All changed owned source files <=500 lines. Preserve source manifests and immutable ancestor locks.

## Review focus
- Resume after partial files or a device change must reject malformed state before mutating training.
- Dead UAVs, masked reset rows and first masked observation must retain valid semantics.
- Packet contention, active ACK, TTL and blackout state must preserve packet custody.
- Interrupted telemetry uploads must not terminate training or silently claim delivery.
- Historical locks remain immutable; V420 verification must cover source additions.

## Tasks
- [x] Reconcile inherited C/D/E patches, RED and GREEN evidence; independently run targeted tests and live tracking readback.
- [x] Domain A: tests/test_v420_scenario_defects.py and new endpoint tests. Finish CPU preflight/unlatch, post-motion sensing/AoI, dead scratch removal; rerun geometry, DS, energy and masked reset regressions.
- [x] Domain B: add tests/test_v420_network_defects.py by reproducing B01..11 against real kernels. Fix ownership, ACK grace, retry allocation, reference PHY and metrics; rerun network and upstream parity regressions.
- [x] Create V420 lock/verifier, provenance, current manifests, 73-item result matrix and runbook.
- [x] Run full repository CPU suite and active CUDA suite, MATD3/MASAC train/checkpoint/resume/1024-world smokes, finite checks and live archive verification on final source.
- [x] Cross-check inherited review findings, resolve material issues, commit verified source and package source+evidence with hashes.

## Closure evidence (16 Dec 2026)
- Fresh complete CPU run: 5041 JUnit tests, 4652 passed, 389 skipped, zero failure/error; 4733 collected node IDs, including runtime subtests in the JUnit total.
- Fresh active CUDA run: 1137 tests, 1135 passed, 2 skipped, zero failure/error, including both 1024-world scale gates.
- 1940 Python/shell/YAML/TOML/requirements files match by path and SHA256 across Sandbox and Vast.
- MATD3 and MASAC genuine CUDA training at E1024: uninterrupted step6 exactly matches learner/optimizer tensors after step4 -> resume step6; horizon3 smoke, not a long scientific experiment.
- Prior online W&B runs and 24 private HF archive files were read back and hashes verified. User approved a new telemetry-only export: 18 private HF files and both W&B runs at steps2/4/6 are verified by download hashes and scalar readback.
- The GPU-host policy test now uses synthetic historical log bytes and inventory, preserving exact-hash/full-scope behavior without requiring export of private historical logs.
- Per-issue 73-row verdict matrix, final JUnit, reproduction commands and hashes are in the external delivery package. No claim of a new 25-agent audit or full production Val100/Test1000 run is made.

## Final close-race follow-up
A deterministic RED test caught worker exit during a regular compaction pass before the forced close pass. A single closing snapshot now governs force and exit. Targeted14PASS on Vast and12PASS on pinned CPU; the complete CPU/CUDA suites above were rerun after the fix. Both E1024 train/resume comparisons were repeated, including forced compaction assertions. Supplied audit ZIP bytes match the earlier source; attached Zhang/Xue papers were cross-checked without changing user baseline decisions.
