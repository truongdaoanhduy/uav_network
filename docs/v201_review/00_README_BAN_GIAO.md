# UAV V201 — Bàn giao full source, phản biện V200 và bằng chứng
Ngày 2026-12-02. Source cha: branch experiment/v200-baseline-fair-sweep-eval-20261202, commit eb80133c36979f6b551667ebcf9c5d100d83526e.

Đầu vào đã đọc là ZIP UAV_V200_FINAL_AUDIT_REMAINING_ISSUES_AND_ACTION_PLAN.zip, SHA256 05e3ace268ea98ac80d4a09614e21f933619719868e5a38098746ad6ef42cc21, gồm 5 documents audit, Kaggle resume/precision, PS/Adam, action plan, bảng CSV. ZIP gốc chỉ có tài liệu, không có source. V201 đối chiếu trực tiếp V200 source trên Vast rồi chạy benchmark mới.

PHẠM VI CHỨNG MINH:
- GPU RTX3060 ĐÃ CHẠY: Warp V157 30x64 environments, 5.76 triệu map values; shared actor forward E1024; Adam 12 separate vs 2 fused 35 steps; MASAC compact replay full-state small E8/R256; 2 shared-agent 66-step pilots.
- UNIT & SOURCE ĐÃ CHẠY: action stochastic and deterministic parity CPU/CUDA, multi-step PS loss/weights, compact replay ring/sparse/next/RNG roundtrip, source policy and manifests.
- CHƯA LÀM: Kaggle 2xT4 execution, real long Train11k/20k→Val100→Test1000, policy Return/Delivery/Coverage comparisons, FULL Kaggle two-session resumability with existing ActorBank/tracking journals.
- KHÔNG ĐẠT: GPU 100x training speedup or mission accuracy 100x. No evidence of return improvement. Baselines remain original canonical MATD3/MASAC and PS ablation, not proposed algorithm.

DIRECTORY:
- docs/v201_review/01_VERDICTS_AND_PAPER_SOURCES.md: claim-by-claim verdict and peer-reviewed sources.
- docs/v201_review/02_TRAIN_VAL_TEST_GPU_VI.md: 1- vs 2-GPU settings, 12h Kaggle and full-flow limitations.
- docs/v201_review/03_IMPLEMENTATION_AND_LIMITATIONS.md: actions, evidence, reproduction.
- reports/v201_evidence: JSON measured on Vast with scope and full provenance.
- audits/v201_evidence: raw logs, full pytest and tests' verification.
- scripts/gpu/v201_*: reproducible experiments.
- tests/test_v201_*: exact numerical/parity/integration tests.
- scripts/gpu/p02_run_state.py: dispatch for exact compact ring full-state capture and restore.
- scripts/gpu/v200_shared_bmm_vanilla.py: now one GEMM for shared actor, preserving independent CTDE critics and per-UAV sampling order.

FROZEN:
No edits to research/zhang_xue V157 scenario, MAC/PHY, reward, shield, action XY2, config YAML, or uav_network/algorithms/baselines/canonical_continuous.py. No BF16, LayerNorm, Huber, reward shaping, new learned UAV actions, or fused Adam turned on by default.

REVIEW DISCLOSURE:
ONE AI, own skeptical SELF-REVIEW and actual tests; do not portray as 2/4 independent subagents.

## Final verified release test summary
Full pytest 1287 PASS, 8 SKIP, 0 FAIL, 7 warnings, 125 subtests on Vast RTX3060 (raw full log: audits/v201_evidence/V201_full_pytest_FINAL.log.gz). Prior stale-manifest gate failures are archived separately. Replay checkpoint is component-complete but Kaggle multi-session resume remains BLOCKED until actor bank/journals and external persistence tests. See 04_SOLO_SKEPTICAL_SELF_REVIEW.md and reports/v201_evidence/V201_EVIDENCE_SUMMARY.json.
