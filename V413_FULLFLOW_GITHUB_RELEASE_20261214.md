# V413 P3_LOW — Full-source GitHub backup (14 December 2026)

This branch is the verified V413 partial release source and its CPU/CUDA
full-flow evidence. The immutable source package SHA256 is
e4c347c228ed86db73926f58b680888c51879f1a30c248b95801bbc65d688e7e.

Main release documents:
- P3 issue review: docs/releases/V413_P3_LOW_20261214/reports/00_READ_FIRST_V413_P3_AUDIT_VI.md
- P3 25 verdicts: docs/releases/V413_P3_LOW_20261214/reports/V413_ALL_25_P3_VERDICTS.json
- Full-flow report: docs/releases/V413_FULLFLOW_CPU_CUDA_20261214/reports/00_READ_FIRST_V413_FULLFLOW_VI.md
- Full-flow structured results: docs/releases/V413_FULLFLOW_CPU_CUDA_20261214/reports/FULL_FLOW_VERIFICATION_V413_RESULTS.json

This contains REAL Warp Neighbor82 source, configs, learner code, tests,
validation logs and repro scripts. No model checkpoints/weights or secrets
are committed.

Validated:
- 443 CPU selected regressions passed + 47 CPU P2/P3/E2E passed.
- 11 targeted CUDA E2E tests passed.
- MATD3 91D and MASAC 92D real-Warp runs on CPU/CUDA, 10 updates each,
  step-8-to-12 full-session checkpoint/resume succeeded (weights excluded).
- 1000 global ticks x 2 CUDA worlds: 3 episode boundaries and no overflow.
- 1024 CUDA worlds x 36 ticks: finite observations/rewards, no overflow.
- Attempted 16-world / 1000-tick run stopped due slow performance
  before completion; not marked PASS.

Known remaining issues are V410-D2-05, V410-D4-11 and V410-D5-05 OPEN,
plus V410-D1-08, V410-D2-08, V410-D5-08 PARTIAL. Existing P1/P2
limitations remain. This is not proof of RL convergence, UavNetSim
packet-trace parity or CUDA sanitizer-clean operation.

Clone including upstream UavNetSim dependency:
git clone --recurse-submodules -b release/v413-p3-fullflow-cpu-cuda-20261214 https://github.com/truongdaoanhduy/uav_network.git

UavNetSim remains a Git submodule pinned at
c2703f24eb58cdb557a5f67ded5c7b0368a964ed.

The previous V399 branch is preserved. This new branch overlays the
authoritative V413 production source and tests but retains historical
scientific documents from the parent branch. The older historical
documents are not part of the V413 source validation manifest.
