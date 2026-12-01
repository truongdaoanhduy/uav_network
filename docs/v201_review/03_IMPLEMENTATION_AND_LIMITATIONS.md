# V201 step-by-step evidence, code changes and reproducibility

## Gate A — FP16 DS belief map (PASS measurement, no policy guarantee)
Script scripts/gpu/v201_ds_precision_probe.py; RTX3060, 64 envs ×30 Warp V157 steps ×6 agents ×500 map dimensions =5,760,000 real values. OBS ABI maps occupy [14:514] (14 base telemetry before maps; 35 HELLO+4 suffix after map). Source world observation FP32, compact replay downcasts these to FP16. CUDA quantizer equivalence is source-level; script uses the same cast directly, it does not insert whole replay.
- map FP16 changed=28899, zeros_lost=7714, ones_created=1024; RMSE=6.03667e-6; max abs=0.000238061.
- map uint16(round(x*65535)) changed=36234, zeros_lost=9407, ones_created=588; RMSE=3.8335e-7; max abs=7.6294e-6.
- min positive real map=1.07373898e-19. FP16 has subnormals, but some values quantize to zero.
- untrained MATD3 Q1 fixed action max abs(Q_FP32-Q_FP16)=5.41285e-6, max abs(Q_FP32-Q_uint16)=1.24797e-7. Not a guarantee for trained Q or mission Return.
- This is evidence to retain original FP16 replay in baseline until trained-policy ablation; uint16 requires its own code/validation, and FP32 53 other channels increases memory.

## Gate B — Shared actor single GEMM (PASS, applied in experimental V201 branch)
Code scripts/gpu/v200_shared_bmm_vanilla.py: _SharedBatchedForwardMixin._shared_raw() uses net(obs.reshape(B*6,D)). Actor action uses same per-UAV stochastic sampling order (MATD3 torch.randn_like contiguous [B,6,2], MASAC sample once per UAV 0..5). MATD3 target actors and MASAC actor update use single batched network forward; critic Q network/loss, entropy, reward, shield and action dimension unchanged. Tests/test_v201_shared_batched_actor_precision.py compare deterministic and stochastic outputs on CPU and CUDA, inactive UAV, 3-step actor/critic weights with original V192.
RTX3060 deterministic E1024 actor inference: MATD3 V192 1.22411ms → V201 0.59347ms (2.0625×), MASAC 2.70633ms →1.99721ms (1.355×). No claims of 2× E2E.

## Gate C — Combined 2 fused Adam (MEASURED and REJECTED)
Code scripts/gpu/v201_merged_adam_benchmark.py with two clones same FP32 weights/grads; 12 separate conventional Adam steps vs 2 fused Adam steps, delayed actor cadence every2, 5 warmup+30 measurements RTX3060. Median separate 2.96594ms, merged fused 3.25938ms (9.9% slower); max absolute parameter difference after 35 steps=1.6391277e-7 (not bit-exact). NOT enabled in training, because it does not measurably improve the selected microbenchmark, and canonical save() expects six optimizer state dicts + separate alpha. Existing experimental fused Adam is per-optimizer, not same as 2 merged Adam. 2-GPU T4 alternative remains UNTESTED.

## Gate D — Compact ring checkpoint core (PASS scoped, full Kaggle resume BLOCKED)
Code scripts/gpu/v201_compact_replay_state.py: explicitly validates exact snapshot format, size/capacity/env/field dtypes/shapes before restoring. Saves observation FP16 and actions FP32, destination int64, reward/terminal, ring kind/next/sparse_ref/pending_ref, sparse terminal pool, pending last vector, previous_slots, free list, RNG, index, size. Tests on CPU and RTX3060 check exact sampler sequence and subsequent add_batch after restoring, including forced sparse discontinuity. scripts/gpu/p02_run_state.py now dispatches capture_replay/restore_replay for compact replay while preserving old CPU tensor replay. scripts/gpu/v201_fullstate_small_gpu_smoke.py runs REAL Warp V157 E8/R256, MASAC original BMM, sample→update→save_full_state→read_full_state→apply_full_state→next sample and optimizer update; PASS, checkpoint ~16.3MB. Does NOT validate 1M snapshot write bandwidth, Kaggle 20GB, actor bank reconciliation, journal resume, 12h multi-session, immutable heldout Test1000. Work needed next is extend actor bank into versioned partial-run manifests with durable-step atomicity, segment finalization and external upload confirmation. DO NOT REMOVE existing resume CLI lock until that is tested.

## Gate E — CPU/GPU synchronization (SOURCE AUDIT, NO UNSAFE CHANGES)
v168_overflow_guard.py has one .item sync every vector step for MAC/PHY overflow. Removing violates fail-closed safety without alternate kernel-owned assert & GPU parity.
scripts/gpu/episode_metrics_v87.py: exactly two unconditional .cpu.numpy calls per vector step (reward,done), extra calls only when done. Rewriting must preserve pre-reset counters and every actual completed episode. No 9-copy unconditional budget.
v196_cuda_compact_replay.py also has implicit CUDA sync in nonzero() / .cpu().tolist(), and .item in sample. Do not assume removing sync is faster: prior V197 microbench optimized replay add/sample slower on RTX3060.
float(loss.detach()) every update causes tiny sync but is also source of finite-metric guard, forensic JSONL. Batching loss telemetry per log_interval changes fault-detection timing. Not changed, no dishonest speed claims.

## Gate F — GPU pilot and full tests
Actual scripts/gpu/run_v151_episode_rollout.py runs V157 E2048/B1024/U2/R524288, FP32 highest, PS branch MATD3 and MASAC, 66 vector steps each and six updates each, status FAIL only for 0/20000 episode target. MATD3 ~5.939s, MASAC ~6.503s on RTX3060. No proof of convergence.
Remaining source policy and unit tests (including 6 actor models and V200 Val/Test contracts) must be PASS. Captured under audits/v201_evidence.

## Commands to reproduce
On Vast source root with .venv:
    .venv/bin/python scripts/gpu/v201_ds_precision_probe.py --envs 64 --steps 30 --out reports/v201_evidence/ds_fp16_real_warp_rtx3060.json
    .venv/bin/python scripts/gpu/v201_merged_adam_benchmark.py --out reports/v201_evidence/merged_adam_rtx3060.json
    .venv/bin/python scripts/gpu/v201_shared_forward_benchmark.py --out reports/v201_evidence/shared_actor_inference_rtx3060.json
    .venv/bin/python scripts/gpu/v201_fullstate_small_gpu_smoke.py --out reports/v201_evidence/fullstate_warp_replay_masac_rtx3060.json
    .venv/bin/python -m pytest -q tests
    .venv/bin/python scripts/maintenance/verify_source_manifests.py --check
    .venv/bin/python scripts/maintenance/check_project_policy.py --scope full

External references: details and URLs in 01_VERDICTS_AND_PAPER_SOURCES.md. All comparison claims based on explicit observed scope, not on Q1 journal name alone.
