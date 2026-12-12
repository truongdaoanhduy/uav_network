# V394 – Sequential CPU root cause, scientific ablations, all 87-claim inventory

## Reproducible source and boundaries
- Parent V393: `b959b232589c06c330aa07b95167eefefc4093f6`.
- Branch: `experiment/v394-mac-reward-pdr-cpu`; exact final commit recorded in ZIP metadata on packaging.
- UavNetSim source pinned, completely untouched: `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.
- Execution: **CPU-only** PyTorch FP32, Warp CPU, learned HELLO and DATA 0.025–0.1 W; ACK fixed 0.1 W by default, opt-in learned 0.025–0.1 W; 6 UAV, 1 GCS, 15 targets, 10 buildings, 3 blackouts, 20×20 DS grid.
- **Not performed:** CUDA/GPU, full 20k-episode MATD3 convergence, proper held-out evaluation of trained policy. Do not mislabel any pilot as convergence.

## Z3-C06: Simultaneous MAC events
- Original suspicion: one-pass ascending-radio Warp event sweep might bias same-time contention or capture. Original SimPy source uses FIFO insertion for equal-time events; generic permutation invariance cannot be assumed for all event types.
- Differential CPU source-based tests: `tests/test_v394_mac_simultaneous_permutation.py` **76 PASS**: 40 two-UAV permutations (slots, injection order, strength, equal power); 36 three-UAV cases (6 injection orderings × 3 strong transmitter indices × 2 slots).
- This finite family gives the same capture GCS outcomes and on-air start events as original SimPy. There is **no proven defect in this subset**, so no speculative network reordering patch.
- Additional **4 exact source PHY ACK/Data overlap parity tests PASS**: 2-hop and 3-hop × 20B and 508B payload. Includes simultaneous overlapping ACK and forwarded DATA intervals, no source/Warp packet trace mismatch. `evidence/024_mac_ack_data_overlap_green.log`.
- Remaining: mixed DATA/ACK exact-timestamp collisions, 1/6/11 multi-channel interleaving, queue-full, source control events at identical timestamps, exhaustive scheduling not proved.

## Z5-C02/C03: DSDV HELLO90/110 discovery and peer-gossip farming
- ROOT: Zhang `mission_v288.py` threshold crossing latch is disabled for default DSDV90/110, allowing one cell repeatedly crossed via evidence fluctuations to earn +10 multiple times. V345 peer gossip/hover metric can additionally repeatedly credit dissemination, not end-to-end confirmed information.
- Direct REAL Warp repro for **both** DSDV90 and DSDV110: local discovery [10,0,10,0,10] = 30 points. With once-per-cell gate: [10,0,0,0,0] = 10.
- FIX as explicit V365 opt-in `--dsdv-anti-farm-v394` (default OFF): requires HELLO90/110 DSDV, enables `zhang_once_per_cell_v387` and `network_information_gain_reward_v387`, suppresses peer novelty bonus in trained objective; GCS high-watermark responds to genuinely increased received DS only. Repeated identical GCS evidence earns zero.
- Targeted RED five failures before feature; GREEN 12 PASS after feature. The historical V345 code is unchanged: **not a global removal of source-equivalent benchmark reward.**
- **12 complete real DSDV CPU training pilots** (3 seeds×HELLO90/110×opt-in OFF/ON; 185 updates each) with matched budgets; see `V394_DSDV_ANTIFARM_12_RUNS.json`, `V394_DSDV_ANTIFARM_12_AGGREGATE.csv` and full per-run JSONs. Reward totals not comparable across objective changes.

| DSDV HELLO mode | Anti-farm? | GCS received | Cutoff PDR | Real retransmits | Peer novelty bonus |
|---|---|---:|---:|---:|---:|
| 90B | No | 318.7 | 92.16% | 1226 | 5587.1 |
| 90B | YES | 339.3 | 95.14% | 1121 | 0 |
| 110B | No | 280.3 | 88.39% | 1331 | 5624.7 |
| 110B | YES | 307.0 | 93.67% | 1260 | 0 |

The pilot anti-farming arms do better on GCS received, cutoff PDR and actual retransmits in this three-seed test, *but* objectives are scientifically different and 185 learner updates do not establish converged policy superiority.

## Z5-C01: PDR at true end of episode, not arbitrary training cutoff
- ROOT: first V393 200-step pilots measured end-of-training-cutoff unique GCS DATA ratio, sometimes with in-flight unresolved TTL cohorts. It is not necessarily mature final PDR.
- NEW real CPU controlled measurement: `scripts/gpu/evaluate_terminal_pdr_v394.py`. Runs complete mission with early data offers, then **real time, with battery/HELLO/MAC running**, but no new DATA offers for >=12 seconds (> packet TTL). Uses V393 completed valid cohort statistics plus independent production counters; error on queue overflow or invalid episode.
- Includes separately captured offered-window cutoff PDR and final TTL-matured episode PDR; no special free post-terminal network drain.
- **9 full real 1,000-step CPU episode runs (3 seeds × offered windows 3,120,400 steps), 2 worlds each**: 18,720 offered, 18,720 delivered, 0 invalid; all had 100% mature PDR under reliable stationary test RF. THIS IS NOT policy PDR or a network performance guarantee.
- Independent extreme tests: a real DATA frame on PHY with zero channel gain reaches no GCS, retries and expires after TTL -> **mature PDR 0%** (test_v394_real_rf_packet_loss_matured.py PASS); direct cohort expiry tracker test also PASS. Thus metric does not silently discard actual losses from denominator.
- Remaining scientific evaluation: moving trained policy, heterogeneous path loss/multi-hop and real packet losses, legitimate full-episode learnt-policy trials. MATD3 convergence deferred at user request.

## Z5-C04: Reward-weight search (two separate metrics, not scalar score)
- Arbitrary reward weighting changes the optimization objective; unlike potential-based shaping, it does not generally preserve the same optimal policy. Do NOT compare differently scaled raw reward totals.
- New `weighted_gcs_v394` objective parameters `reward_local_weight_v394 in [0,1]` and `reward_gcs_weight_v394 in [0,50]` fail closed on invalid values, appear in JSON/effective manifest, are included in exact resume contract, and have RED→GREEN targeted tests including both ACK modes.
- Training equation: adjusted mission = Zhang mission − (1−local_weight) × Zhang cognitive/discovery components; GCS info shaping = gcs_weight × received GCS high-watermark gain. Other pre-existing energy, retry and safety penalties unchanged.
- Original V393 3 preset weights ×3 seeds×2 ACK = 18 pilots; V394 additional four weighted pairs (1/0, 0.5/4, 0.5/8, 0.25/8) ×3 seeds×2 ACK =24 pilots. Total 42 matched-budget CPU 8world×200step×185 MATD3 updates, with Pareto comparison on GCS delivered, cutoff PDR, DATA actual reTX, failed ACK and radio J.
- Two additional previously unused seeds 47/48 × candidate arms {1/2 baseline, 0.5/4, 0.5/8, 0.25/8} ×two ACK = 16 more pilots. **These are fresh training instances**; not a held-out test of a trained model on unseen envs.
- Total grid & screening runs 58 CPU pilots; no full actor convergence, no claim of globally optimal reward weights.

### Reward grid: 3-seed average across both ACK settings

| ACK | Local / GCS | Unique GCS DATA | Offered GCS | Cutoff PDR | Real DATA retries | Radio J | Pareto (five criteria) |
|---|---|---:|---:|---:|---:|---:|---|
| fixed | 0 / 2 | 434.7 | 474.3 | 91.66% | 3019 | 1933.02 | Yes |
| fixed | 0.2 / 24 | 374.0 | 400.7 | 93.35% | 1720 | 1930.29 | Yes |
| fixed | 0.25 / 8 | 421.3 | 459.3 | 91.84% | 2728 | 1932.49 | Yes |
| fixed | 0.5 / 4 | 420.3 | 460.0 | 91.52% | 2256 | 1931.81 | Yes |
| fixed | 0.5 / 8 | 392.7 | 434.0 | 90.43% | 2103 | 1931.48 | Yes |
| fixed | 1 / 0 | 296.0 | 322.0 | 91.74% | 1234 | 1929.18 | Yes |
| fixed | 1 / 2 | 306.0 | 332.0 | 91.86% | 1256 | 1929.19 | Yes |
| learned | 0 / 2 | 479.7 | 532.3 | 90.20% | 3413 | 1933.66 | No |
| learned | 0.2 / 24 | 419.0 | 454.7 | 92.22% | 2517 | 1932.04 | No |
| learned | 0.25 / 8 | 503.3 | 550.0 | 91.51% | 3210 | 1933.26 | Yes |
| learned | 0.5 / 4 | 405.7 | 434.7 | 93.33% | 2245 | 1931.66 | Yes |
| learned | 0.5 / 8 | 426.7 | 461.7 | 92.56% | 2197 | 1931.49 | Yes |
| learned | 1 / 0 | 345.7 | 368.0 | 93.93% | 1396 | 1929.70 | Yes |
| learned | 1 / 2 | 349.7 | 373.3 | 93.69% | 1443 | 1929.76 | Yes |

### Robustness re-screening: five-seed mean (44–48)

| ACK | Local / GCS | GCS received | ΔGCS vs Zhang baseline | Cutoff PDR | ΔPDR percentage-points | Real reTX | ΔreTX |
|---|---|---:|---:|---:|---:|---:|---:|
| fixed | 1 / 2 | 297.6 | +0.0 | 92.55% | +0.00 pp | 1255 | +0 |
| fixed | 0.5 / 4 | 427.0 | +129.4 | 92.26% | -0.29 pp | 2151 | +895 |
| fixed | 0.5 / 8 | 392.6 | +95.0 | 91.53% | -1.02 pp | 1896 | +641 |
| fixed | 0.25 / 8 | 432.0 | +134.4 | 91.75% | -0.80 pp | 2624 | +1369 |
| learned | 1 / 2 | 326.6 | +0.0 | 93.38% | +0.00 pp | 1314 | +0 |
| learned | 0.5 / 4 | 382.2 | +55.6 | 93.72% | +0.34 pp | 1999 | +685 |
| learned | 0.5 / 8 | 391.0 | +64.4 | 93.60% | +0.22 pp | 1891 | +577 |
| learned | 0.25 / 8 | 475.0 | +148.4 | 91.90% | -1.48 pp | 2963 | +1648 |

### Evidence-backed research decision
- The five-seed baseline (1,2) remains the best historical reproduction anchor and often has substantially lower retransmission and RF energy.
- For fixed ACK: (0.5,4) is an optional traffic-focused candidate; delivered increases and PDR is close to baseline, but retransmissions rise substantially.
- For learned ACK: (0.5,8) is an optional balanced traffic candidate; delivered and cutoff PDR increase modestly in these five seeds, but retransmissions rise; (0.25,8) boosts volume most while sacrificing efficiency.
- **Do not set these automatically as default**. Real-policy held-out throughput/PDR, longer training convergence, energy budget and documented research objective are necessary for a defensible “optimal” claim.

## Every remaining alleged defect / design difference
- `V394_ALL_87_AUDIT_STATUS.csv`: every one of the original 87 claims with historical V389 disposition, exact issue ID, source location, severity, evidence of current V394 and reachability; **52 old NOT_REPRODUCED are not confirmed active defects**.
- `V394_ALL_REMAINING_ISSUES.md`: complete human-readable 87-row inventory plus expanded text for all old unclosed/design risks.
- Important unclosed: Z3-C06 mixed event tie exhaustive proof; Z5-C02/C03 legacy V345 default objective; Z4-C01 local/global oracle scientific target; Z5-C04 long-run reward optimum; Z4-C06 hardware calibration; Z5-C09 AoI ageing OFF; Z5-C11 local Actor DS FoV memory; Z5-C12 DS correlation; Z2-C06 idle energy marginal vs total; Z2-C08 warmup action disk boundary concentration; Z2-C11/12 critic/logits/compute; Z3-C18/19/20/21 intended UavNetSim parity/CPU constraints; unresolved MASAC/AMP but not active FP32 trainer.
- Explicit user deferrals: GPU OOM/CPU–CUDA parity, long MATD3 convergence; neither tested or claimed fixed here.

## Test log and scientific reproducibility files
- 76 distinct MAC permutation tests: `evidence/002_mac_3sender_permutation.log`.
- DSDV farming original/opt-in Warp evidence: `evidence/003_dsdv_root_probe.log`; RED `004_dsdv_antifarm_red.log`; GREEN `005_dsdv_antifarm_green.log`, and 3-seed pairwise file.
- Terminal PDR RED/GREEN: `007_terminal_pdr_red.log`, `008_terminal_pdr_green.log`, `012_pdr_cutoff_red.log`, `013_pdr_cutoff_green.log`; true zero RF gain loss test `021_real_rf_loss_pdr_correct_source.log`.
- Parameterized reward RED/GREEN: `009_weighted_reward_red.log`, `010_weighted_reward_green.log`; 42-run Pareto results `V394_REWARD_GRID_42_TOTAL_AGGREGATE.csv`; new-seed screen `V394_REWARD_FIVE_SEED_ROBUSTNESS.csv`; full individual JSON runs in folder.
- Final V394 wide/legacy CPU JUnit and source SHA manifest verification will be recorded after complete test gate and release packaging.

## No source corruption / comparison target
- Pinned `third_party/UavNetSim` never modified; the source-derived MAC tests run original simulation.
- Baseline `zhang_oracle_v392`, DSDV default farming gate OFF, reward fixed mode and physical power cap are unchanged in execution. New features only activated through explicit opt-in.
- All V394 testing runs on Warp CPU and PyTorch FP32; CUDA unavailable and user explicitly asked to postpone.

## Final FULL CPU regression results (source-tree V394)

- **Broad CPU gate: `1430 passed, 74 skipped, 20 deselected`, exit 0**, full provenance `evidence/030_cpu_gate_broad_command.json`, log `evidence/030_cpu_gate_broad.log`, JUnit `evidence/030_cpu_gate_broad.xml`, exact process result `evidence/030_cpu_gate_broad_exit_code.txt`. The 20 deselected tests are **historic pinned source SHA tests carried from V390**, not newly invented exclusions to hide V394 defects.
- **Legacy CPU CI: `272 passed, 65 skipped`, exit 0**, source `evidence/030_cpu_gate_legacy_command.json`, log `evidence/030_cpu_gate_legacy.log`, JUnit `evidence/030_cpu_gate_legacy.xml`, exit result `evidence/030_cpu_gate_legacy_exit_code.txt`.
- **Zero errors in the tested CPU paths**; passing bounded simulation and regression does not prove the entire algorithm/paper is physically exact or all 87 prior audit issues resolved.
- New V394 fully tested default/opt-in paths were exercised in the same pytest command with historic V393/V392 suites, avoiding baseline drift. In particular, original UavNetSim source was never patched for artificial equivalence.
- Additional source data reproduction: 76 same-time multi-source permutation tests and 4 original mixed ACK/DATA timeline traces, DSDV90 and DSDV110 anti-farming paired controlled CPU training, real full 1000-step terminal PDR with a 12+ step no-new-DATA TTL-tail, and actual on-air RF-zero-gain loss -> 0% PDR cohort.

## User-requested deferrals and conservative recommendation

- CPU research tasks in scope are complete to their **bounded verification scopes**, not exhaustive proofs.
- **Do not launch CUDA/GPU or train MATD3 to convergence** until explicitly requested; user specifically postponed these two.
- Retain V393 Zhang local/GCS `(1,2)` default, ACK fixed 0.1 W default, and 0.1 W maximum learned HELLO/DATA. New DSDV anti-farming, learned ACK and reward-weighted objectives are opt-in research hypotheses. Their 185-update pilot improvements can be unstable beyond tested seeds and do NOT demonstrate learned-policy convergence.
- Priority residual CPU issues outside the four requested: `Z5-C11` Actor DS/FoV observation; `Z5-C12` DS sensor temporal/spatial correlation; `Z4-C08` physical radio energy ledger coverage; `Z2-C11` masked/discrete Actor/Critic update. See 26-row residual classes and **all 87 exact original claims** in the accompanying CSV/MD inventory.
