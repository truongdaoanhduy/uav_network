# V393 – sequential evidence-driven root-cause investigation, CPU only

## Source, scope and goal
- Baseline: V392 commit `98d30ec898c51e3990d1c064af5fd40ecfd7ec94`, branch `experiment/v393-sequential-rootcause-cpu`.
- Pinned original UavNetSim at `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`. **DO NOT EDIT upstream.**
- 6 UAVs, 1 GCS, 15 targets, 10 buildings, 3 blackout zones, 20x20 DS grid, Neighbor82 HELLO, no-shield Zhang movement, learned HELLO/DATA 25–100mW and selectable ACK fixed 100mW/learned 25–100mW.
- Train/test CPU only: PyTorch FP32, Warp CPU, zero GPU test. This is an experiment branch, **not** all 87 audit claims fixed or independently peer-reviewed implementation.
- Historic V391 87-claim triage: `docs/v391_cpu_audit/87_CLAIMS_V391_TRIAGE.csv`; numerous allegations `NOT_REPRODUCED`, design tradeoffs not automatically bugs.

## Root causes and scope of the changes (in priority order)

| Audit claim | Precise source / root cause | Action / red-green evidence | Scope / remaining |
|---|---|---|---|
| **Z4-C01 (CRITICAL research)** | `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`, `_compute_zhang_reward_v288`: per-cell local `net.ledger_gen[e,u,u,c]` enters global team reward without GCS receipt. Real Warp test from V391 establishes the self-evidence credit even with no delivery. **Centralized TRAINING reward alone is legal CTDE; not proven Actor-observation leak**. | `scripts/gpu/one_hop_reward_v393.py`: opt-in `gcs_delivered_v393` subtracts just the Zhang oracle cognitive/discovery terms from the trainer signal; computes GCS information bonus from monotonically confirmed GCS ledger. Preserve Zhang original `zhang_oracle_v392` baseline. RED6 => targeted GREEN11, plus checkpoint tests. | Original Zhang reward still exists in World and baseline by design; effect on full convergence unproven. GCS-only reward is an **experimental objective change**, not wholesale deletion. |
| **Z5-C04 (HIGH research)** | Original combined reward weights `1 × Zhang local` and `2 × GCS credit` have divergent scales; `scripts/gpu/train_one_hop_power_v365.py` and `scripts/gpu/train_joint_radio_v345.py`. | Third opt-in mode `gcs_balanced_v393`: `0.2 × Zhang local` and `24 × GCS`; compare CPU 3-seed matched-budget versus original and GCS-only. **These weights are only a disputed audit hypothesis**, not verified optimal. | Trade-off across ACK error, throughput and retransmission; cannot select a universal best from 185 updates/arm. |
| **Z3-C07 (HIGH MAC)** | Audit wanted ACK to wait DIFS/BACKOFF. But ORIGINAL `third_party/UavNetSim/routing/dsdv/dsdv.py` constructs and directly `phy.unicast()` ACK after SIFS; generic DATA contention lives in `mac/csma_ca.py`. | Reject suggested MAC ACK DIFS/backoff patch as source-inconsistent. Run `test_v315_mac_packet_trace_exact.py`, `test_v308_upstream_simpy_timeline_parity.py`, `test_v315_dsdv_event_parity.py`: **25 PASS**; log `evidence/009_uavnetsim_exact_trace.log`. | Selected source/Warp traces match; **NOT** proof of exhaustive all event schedules or future GPU parity. |
| **Z3-C09 (HIGH metrics)** | `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` increments old `stats_retry` on ACK timeout even when terminal expiry means no further DATA RF attempt. Treating this as actual retransmissions was false. | Preserve legacy `stats_retry` semantics and reward, add `stats_retransmit_started_v393` increment **only** in `_start_v67()` when DATA re-enters PHY with retry>0. Add `mac_actual_retransmit_starts_v393` to results. 2 RED => 11 targeted PASS. | Old `mac_retries` stays ACK timeout count for benchmark compatibility. |
| **Z5-C01 (HIGH metric)** | Cohort cutoff arrival ratio was mistakenly tempting as final PDR even though 10s TTL episodes may be incomplete. | `scripts/gpu/one_hop_metrics_v387.py`: compute separate `matured_valid_pdr_percent_v393` over completed, noninvalid, TTL-matured episodes; `None` otherwise. Checkpoint history unknown marked unrecoverable. 3 RED => 7 PASS. | Eight-world 200-step pilots are **not** long mature episode PDR. Never rename cutoff ratio as mature. |
| **Z4-C08 (HIGH metric)** | `scripts/gpu/moving_network_endurance_v372.py` used signed `led['flight_j']` contaminated by float32 rounding. | Use `flight_physical_j` and separately report `battery_rounding_j`; preserve exact total energy conservation. 1 RED => 19 PASS. | Broader physical-model assumption is separate. |
| **Z4-C06 (HIGH research physics)** | `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py` previously computes **steady-level final-speed** Zeng flight energy, ignoring acceleration induced tilt and positive kinetic work. This differs materially from existing authoritative Python `rotary_energy.py:zeng_propulsion_power_with_accel_w`. | Add opt-in `accel_energy_optin_v393` to Warp no-shield mission, CPU-oracle-parity `_zeng_accel_power_w_v393`, conservative full-step preflight reserve. Test 8 motion cases, identical XY commands, battery debit, constraint validation, both learned/fixed ACK, checkpoint/CLI and bound tests; red3 => GREEN. Keep disabled by default. | Not validated by real-flight hardware, not for shield branch, and not a proof that this augmented Zeng+positive KE model is uniquely correct. GPU unavailable. |
| **Z3-C06 (HIGH possible same-time events)** | A single ascending-radio event sweep can matter with exact simultaneity; existing `ready_mask` already handles aligned queued frame starts. | Review and execute 25 source/Warp MAC & DSDV event trace tests, no unproven reorder patch. | Exhuastive permutation/property trials remain a future test; **not claimed fixed**. |
| **Z3-C02 (HIGH possible ACK queue)** | `_qpush_v67()` protects selected `active_slot` at any FIFO position; DIFS/BACKOFF/SIFS with no active slot protect p0, and ACK may evict a *queued* DATA tail. | Existing ACK queue tests `test_v385_ack_full_queue.py`, `test_v387_x3_c01_ack_no_starve.py`, `test_v388_ack_queue_ownership.py`, `test_v391_z3_c04_evicted_pdr_censor.py`: 18 PASS, no evidence justifying speculative change. | More adversarial full-flow traces would still help; no patch. |
| **Z5-C02/C03 (CRITICAL historical legacy)** | Gossip/hover discovery count farming reported on legacy DSDV/HELLO90/110 and V345 objective; active Neighbor82 uses GCS high-watermark credit and one-shot discovery. | Keep old source-fidelity baselines frozen, do not silently delete/edit historical rewards. | Legacy reward policy remains unmodified; test an opt-in new policy if legacy is promoted to production later. |

## Controlled CPU experiments

- **18 source-faithful / GCS reward ablation runs**, seeds 44/45/46 × three reward modes × two ACK modes: 8 vector worlds/run × 200 seconds, batch 64, warmup 128 transitions, 185 MATD3 updates, replay 4096, HELLO82 Neighbor82, 0.1W learned RF ceiling. See `V393_REWARD_PAIRED_COMPARISON.json` and 18 individual detailed JSONs.
- **6 acceleration model runs**, seeds 44/45/46 × ACK fixed/learned, Zhang reward original and `accel_energy_optin_v393=True`, same budget; see `V393_ACCEL_REWARD_PAIRED_COMPARISON.json` and six full JSONs.
- **Baseline parity after extending code**: reran seed44 Zhang default with fixed and learned ACK, **12 metrics for each identical before/after accel opt-in**; log `evidence/017_v392_parity_after_accel.log`.
- In total **24 independently trained pilot runs**, none is 20k-episode convergence or mature GCS cohort PDR; same seed **does not** freeze the Actor trajectory when reward/action dimension differs.

| Reward mode (Zhang local / GCS gain) | ACK mode | GCS received / offered average | Cutoff delivery % | Real DATA reTX | ACK timeouts | ACK PHY fails | Radio energy J |
|---|---|---|---:|---:|---:|---:|---:|
| 1.0 / 2 | fixed | 306.0 / 332.0 | 91.86 | 1256 | 1630 | 234 | 1929.19 |
| 1.0 / 2 | learned | 349.7 / 373.3 | 93.69 | 1443 | 2118 | 351 | 1929.76 |
| 0.0 / 2 | fixed | 434.7 / 474.3 | 91.66 | 3019 | 4154 | 481 | 1933.02 |
| 0.0 / 2 | learned | 479.7 / 532.3 | 90.20 | 3413 | 4854 | 567 | 1933.66 |
| 0.2 / 24 | fixed | 374.0 / 400.7 | 93.35 | 1720 | 2260 | 305 | 1930.29 |
| 0.2 / 24 | learned | 419.0 / 454.7 | 92.22 | 2517 | 3594 | 448 | 1932.04 |

### Zeng energy acceleration ablation: original Zhang reward

| ACK | Steady mean flight J | Acceleration-aware mean flight J | Relative change | GCS received steady / acceleration |
|---|---:|---:|---:|---|
| fixed | 6,269,120.07 | 6,431,849.94 | +2.60% | 306.0 / 301.0 |
| learned | 6,202,347.87 | 6,362,100.69 | +2.58% | 349.7 / 349.3 |

## Decisions and limitations

- **Do not replace the default Zhang reward with GCS-only** based only on pilot. GCS-delivered mode increased traffic and actual DATA retries ~2.4x in our 3-seed 200-step pilot; average GCS delivered higher, but offered demand also higher and cutoff PDR sometimes lower. `gcs_balanced_v393` still remains speculative.
- **Fixed ACK 100mW remains source-faithful default** and learned 25–100mW ACK stays opt-in. In GCS-centric runs learned ACK often causes more failures; do not judge superiority by GCS count alone.
- **Acceleration flight energy** comes from local CPU Zeng extension with positive kinetic debit, uses dt1 and v/a constraints and CPU parity on the active Zhang no-shield path. It is not original UavNetSim's energy method and is not automatically the preferred paper model.
- The source itself has an acceleration-aware Python battery model; V393 provides Warp CPU parity, not new proof of empirical flight physics. Source references: Zeng, Xu & Zhang 2019 IEEE TWC; Yan, Chen & Yang 2021 IEEE Wireless Communications Letters (10:2009–2012); pinned UavNetSim code.
- `Z3-C06` exhaustive simultaneous event semantics, non-neighbor82 legacy `Z5-C02/C03`, source SHA history, and any other unverified V388 audit allegations are NOT implicitly fixed.
- **GPU/CUDA parity and true full-training convergence not yet executed.** FP32 is used throughout active CPU training.

## Paths, commands, and proofs

New code: `scripts/gpu/one_hop_reward_v393.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/propulsion_energy_v393.py`, `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py` and existing learner/network integration.

Select reward: `--reward-information-mode-v393 zhang_oracle_v392|gcs_delivered_v393|gcs_balanced_v393`.
Select ACK: `--ack-power-mode fixed|learned`.
Select acceleration physics: `--accel-energy-optin-v393` (requires no-shield, opt-in only).

Raw evidence `evidence/001..017`; run results in this directory. `SOURCE_SHA256_MANIFEST.json` must be regenerated after staging final changes. Broad CPU and legacy CI will be recorded after this report's initial generation.

Full code ZIP under 45 MiB must be verified via CRC, per-file SHA and cold extraction + CPU tests.

## Verified FINAL CPU gates (after compatibility correction)

1. First full CPU run exposed one genuine ABI regression in the experimental acceleration implementation: the legacy `_move_nominal_force_v284` Warp kernel still had external 14-argument test call sites. The new implementation had added a fifteenth argument. **Not a numerical physics failure.** Original failed gate: **1321 PASS, 1 FAIL, 74 SKIP, 20 historic SHA deselected**, log `evidence/020_full_cpu_BEFORE_ABI_FIX.log`.
2. Fixed by restoring the **exact 14-argument V392 kernel body** and implementing a separate opt-in `_move_nominal_force_accel_v393` kernel. No historic caller/test change. Targeted ABI gate **17 PASS**: `evidence/022_abi_fix_green.log`. Training parity with the 6 acceleration pilot runs: 11 exact metrics per ACK arm: `evidence/023_accel_kernel_split_parity.log`.
3. **Final full CPU: 1322 PASS, 74 SKIP, 20 historic SHA deselected, 0 FAIL, exit 0**; see `evidence/020_full_cpu_final.log`, `evidence/020_full_cpu_final.xml`, `evidence/020_exit_code.txt`, and exact args `evidence/020_command.json`.
4. **Legacy CPU CI: 272 PASS, 65 SKIP, 0 FAIL, exit 0**; see `evidence/021_legacy_cpu_final.log/.xml`, `evidence/021_exit_code.txt`, and command JSON.
5. All 24 experimental CPU runs completed with 185 actual MATD3 updates/run and no MAC overflow. The active `max_learned_power_w=.1 W` cap is checked; code does not learn FP16 or use CUDA. Training wall times are in per-run JSONs.
6. Unmodified default Zhang + ACK fixed or learned reproduced exactly 12 metrics each across seed44 8env×200 step before/after acceleration feature addition: `evidence/017_v392_parity_after_accel.log`.
7. `Z3-C02` ACK queue targeted suites 18 PASS (`evidence/010_ack_queue_targeted.log`); selected source/Warp SimPy packet-event traces 25 PASS (`evidence/009_uavnetsim_exact_trace.log`). These do not imply exhaustive all event permutations.

## Honest incomplete items

- No GPU/CUDA parity or full 20,000-episode training. No mature full-episode PDR for these 200-step pilots.
- No exhaustive same-time MAC permutation proof (`Z3-C06`). No overhaul of legacy DSDV/HELLO90/110 reward-farming (`Z5-C02/C03`). No unilateral rewrite of source-faithful UavNetSim MAC semantics.
- No proof that opt-in `gcs_balanced_v393` coefficients 0.2 / 24 are optimal. No real-flight calibration for acceleration-aware power, although the Warp implementation matches the existing CPU formula and conservative reserve bound for tested cases.
- No claim all original 87 allegations are bugs or all fixed. The older `NOT_REPRODUCED` claims remain unconfirmed, not automatically open production failures.
