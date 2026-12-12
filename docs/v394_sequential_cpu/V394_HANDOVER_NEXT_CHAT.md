# V394 Full-source CPU handover

## Source and limits
- Parent V393 stable CPU commit: `b959b232589c06c330aa07b95167eefefc4093f6`.
- Branch: `experiment/v394-mac-reward-pdr-cpu`. Final commit in source release metadata.
- Original UavNetSim pinned `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`; do not edit upstream source while calibrating parity.
- FP32-only PyTorch MATD3, Warp CPU, 6 UAV / 1 GCS, 15 targets, 10 buildings, 3 no-network circles, 1000×1000m, 20×20 DS; UAV learned HELLO/DATA RF 0.025–0.1 W, fixed ACK 0.1 W or learned ACK opt-in 0.025–0.1 W. GCS HELLO 0.1 W.
- GPU, CUDA parity, GPU OOM and full MATD3 convergence are **deliberately deferred** at user request. No claim these are verified.

## New code / research modes
- `tests/test_v394_mac_simultaneous_permutation.py`: 76 exact source SimPy/UavNetSim vs Warp same-time DATA permutations 40+36 cases, 2/3 transmitters.
- `tests/test_v394_mac_ack_data_source_overlap.py`: four two/three-hop source ACK+DATA overlap exact trace tests 20B/508B. Remaining all-event-tie proof unaddressed.
- `--dsdv-anti-farm-v394` true only when DSDV90/110: use one-shot per-cell Zhang discovery and GCS high-watermark information gain; do not reward peer gossip retransmission. Original DSDV legacy default unchanged. Real Warp threshold recrossing old 30 vs new10 in a single cell. Paired 12 CPU pilots see report.
- `scripts/gpu/evaluate_terminal_pdr_v394.py`: true full-episode real CPU controlled fixed 100mW traffic, then >=12s no new DATA to age TTL while motion/energy/radio still run; reports early-window PDR and final valid matured PDR separately. 9×1000-step trials delivered 18,720/18,720; real failed PHY packet expiry test returned mature PDR0. **Not learned policy PDR**.
- `--reward-information-mode-v393 weighted_gcs_v394`, `--reward-local-weight-v394`, `--reward-gcs-weight-v394` scientific ablation only, finite guards, checkpoint contract. Keep frozen Zhang default unchanged.
- `scripts/gpu/analyze_reward_ablation_v394.py` Pareto front across GCS packets (max), cutoff packet ratio (max), actual RF DATA reTX (min), ACK PHY failed (min), radio joules (min). Do not compare different scaled reward sums.

## Experiments and decisions
- V393 18 + V394 new 24 =42 three-seed same-budget reward pilots. Additional 16 fresh-seed 47/48 robustness pilots =58. All 8env×200step, 185 MATD3 updates each, CPU FP32.
- Five-seed robustness `docs/v394_sequential_cpu/V394_REWARD_FIVE_SEED_ROBUSTNESS.csv`. Keep baseline local/GCS(1,2); optional fixed ACK candidate(0.5,4) and learned ACK candidate(0.5,8) for delivered GCS vs retry/PDR trade-off. Neither optimal; no converged held-out policy evaluation.
- DSDV90 and DSDV110 × anti-farming OFF/ON ×3 seed =12 more FP32 pilots. The protected path has zero peer novelty bonus, better cutoff PDR and fewer actual reTX in those pilots; preserves legacy controls.
- 9 complete 1k-step stationary network episodes ×2 worlds, three seed, offered windows3/120/400, mature PDR100%, no invalid. Forced zero-gain actual radio loss, mature PDR0 test.
- All 87 audit claim verdicts and remaining issues: `docs/v394_sequential_cpu/V394_ALL_87_AUDIT_STATUS.csv` and `docs/v394_sequential_cpu/V394_ALL_REMAINING_ISSUES.md`. Historical 52 NOT_REPRODUCED not equivalent to fixes; 13 DESIGN_NOT_CHANGED generally not bugs.

## Tests and release
- Evidence red/green and matched raw JSON/CSV in `docs/v394_sequential_cpu` and `docs/v394_sequential_cpu/evidence`.
- V393 broad baseline 1322 passed, 74 skipped,20 historic SHA exclusions; legacy 272 passed,65 skipped. Final V394 gate log and JUnit will be included and stated after verification.
- Source SHA manifests under `SOURCE_SHA256_MANIFEST.json` and `research/zhang_xue/SHA256_MANIFEST.json`; verify after extracting ZIP with `python3 scripts/maintenance/verify_source_manifests.py --check`.
- Never start GPU/long MATD3 training without explicit new request. Don't assume all 87 original allegations are true or fixed.

## Final verified V394 CPU checks

- **Broad final: 1430 PASS, 74 SKIP, 20 historical SHA deselected, 0 FAIL, exit 0**.
- **Legacy CI final: 272 PASS, 65 SKIP, 0 FAIL, exit 0**.
- Exact commands/JUnit: `docs/v394_sequential_cpu/evidence/030_cpu_gate_broad_command.json` and `030_cpu_gate_legacy_command.json` with corresponding `.log`, `.xml`, `_exit_code.txt`.
- Full-source ZIP contains all original pinned UavNetSim source and reports/JSON/CSV/test evidence for the V394 experiments, plus exact V393 predecessor source and docs.
- Note: 26 remaining old audit claims are either unverified, partial, deliberate design differences or bounded CPU tests; 52 other old claims were NOT_REPRODUCED (not 52 code fixes); GPU/convergence deferred.
