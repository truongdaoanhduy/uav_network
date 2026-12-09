# V373 — ACK power + GCS HELLO fair PHY/MAC ablation

**Date 2026-12-09.** Implemented on an opt-in branch cloned from V372. Real CPU Warp PHY/MAC, actual MATD3 updates, real battery charging, no claim of CUDA parity or policy convergence.

## What was fixed in networking

1. Direct hop ACK sidecars (UavNetSim-style DSDV): `ack_tx_power_w` now controls desired RX, source ACK interference, channel busy/CCA, and overlap-weighted SINR. A first attempt mistakenly kept subtracting the 0.1W self signal when ACK was 0.5W; this made ~all ACKs appear to fail. This bug was caught, corrected and verified with a single isolated ACK self-interference invariant. **Discard all tests before this fix.**
2. Queued application E2E ACK (project extension, NOT original UavNetSim): `ack_tx_power_w` is latched as the actual E2E ACK RF power; DATA power remains a separate action. The legacy MAC ACK transmit state also uses the chosen ACK power.
3. ACK PA battery: power `0.5 + P_ACK / 0.2` watts DURING ACTUAL ACK TX, charged via `tx_airtime - hello_tx_airtime - data_tx_airtime`. Cross-window ACK airtime is already handled by original event scheduler. Reward includes ACK energy, not just HELLO/DATA, so Critic is not penalized with a stale reward.
4. GCS DSDV HELLO: in V372 the six UAV HELLO powers may be 500mW but the seventh GCS HELLO was always 100mW. V373 adds `gcs_hello_power_w`; opt-in 500mW is applied before initial 600ms HELLO warmup AND immediately before each MAC step, including the subclass adapter that overwrites it to 100mW. The GCS is mains powered: GCS radio joules are excluded from UAV battery, as in V372.
5. Event budget: the first broken 500mW ACK code tripped max_events=4096 because the wrong SINR caused retransmission storms. After fixing self-interference, a real 4096-event check succeeded; it is NOT necessary to increase event budget for ACK500 in that verified smoke. Full paired benchmarks use the SAME 16384 event budget for all arms to avoid an event budget confound.
6. Baseline preservation: V372 ACK100/GCS_HELLO100 behavior matches exactly over **192 source-metric comparisons**, six policies × two observation architectures ×16 fields; source `reports/v373_baseline_v372_parity.json`. No legacy PHY settings overwritten.

## What is compared

Actor always learns XY2 plus recipient (SILENT/six UAV/GCS). A: both HELLO and DATA fixed at selected cap, B: HELLO fixed and DATA learned up to cap, C: both learned up to cap. ACK is fixed and not an Actor action. Four controlled RF triples (UAV HELLO/DATA cap, GCS HELLO, ACK):
| Experimental group | HELLO/DATA UAV cap | GCS HELLO W | ACK W | Why |
|---|---:|---:|---:|---|
| T0 legacy cap100 | 0.1 W | 0.1 | 0.1 | lower-cap reference |
| T1 V372 higher cap | 0.5 W | 0.1 | 0.1 | original higher-cap reference |
| T2 GCS control matched | 0.5 W | 0.5 | 0.1 | isolate GCS HELLO effect |
| T3 ACK matched | 0.5 W | 0.5 | 0.5 | isolate ACK effect relative T2 |

Every table row below is a short pilot of 4 seeds (44,55,66,77) ×4 CPU worlds×40 timesteps, with 152 learner updates aggregated across four seeds. No full 20k training, no checkpoint convergence. Same initial scenario seed; actions can change future geometry and offered load.

### HELLO 90B60D

| Cap / GCS HELLO / ACK (W) | Policy | GCS DATA | GCS MAX info gain | ACK PHY fail | Retry | ACK PA+baseline J | UAV battery drain J |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.1 / 0.1 / 0.1 | A: HELLO/DATA fixed | 372 | 8,232 | 270 | 944 | 1.303 | 1,510,165.9 |
| 0.1 / 0.1 / 0.1 | B: DATA learned | 590 | 7,571 | 285 | 1,086 | 1.094 | 1,567,489.8 |
| 0.1 / 0.1 / 0.1 | C: both learned | 599 | 9,049 | 325 | 1,306 | 1.363 | 1,522,060.7 |
| 0.5 / 0.1 / 0.1 | A: HELLO/DATA fixed | 446 | 8,798 | 377 | 1,047 | 1.458 | 1,479,811.7 |
| 0.5 / 0.1 / 0.1 | B: DATA learned | 546 | 8,607 | 380 | 978 | 1.426 | 1,440,688.8 |
| 0.5 / 0.1 / 0.1 | C: both learned | 524 | 8,820 | 362 | 914 | 1.410 | 1,378,570.6 |
| 0.5 / 0.5 / 0.1 | A: HELLO/DATA fixed | 446 | 8,798 | 377 | 1,041 | 1.460 | 1,479,811.6 |
| 0.5 / 0.5 / 0.1 | B: DATA learned | 545 | 8,607 | 382 | 998 | 1.427 | 1,440,705.5 |
| 0.5 / 0.5 / 0.1 | C: both learned | 526 | 8,702 | 364 | 914 | 1.413 | 1,378,175.1 |
| 0.5 / 0.5 / 0.5 | A: HELLO/DATA fixed | 444 | 8,937 | 335 | 911 | 4.283 | 1,480,218.9 |
| 0.5 / 0.5 / 0.5 | B: DATA learned | 546 | 8,605 | 344 | 853 | 4.102 | 1,440,099.4 |
| 0.5 / 0.5 / 0.5 | C: both learned | 518 | 8,632 | 333 | 871 | 4.159 | 1,381,009.6 |

Source JSON: `reports/v373_final_gcs_ack_90B60D_4seeds_40steps.json`.

**T2 vs T3: change ONLY ACK power while keeping GCS HELLO500 and policy class/RF caps identical.**

| Policy | Retry T2 → T3 | Δ retries | ACK PHY failures T2 → T3 | GCS DATA T2 → T3 |
|---|---:|---:|---:|---:|
| A: HELLO/DATA fixed | 1,041 → 911 | -12.49% | 377 → 335 | 446 → 444 |
| B: DATA learned | 998 → 853 | -14.53% | 382 → 344 | 545 → 546 |
| C: both learned | 914 → 871 | -4.70% | 364 → 333 | 526 → 518 |

### HELLO 110B90D

| Cap / GCS HELLO / ACK (W) | Policy | GCS DATA | GCS MAX info gain | ACK PHY fail | Retry | ACK PA+baseline J | UAV battery drain J |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.1 / 0.1 / 0.1 | A: HELLO/DATA fixed | 367 | 9,710 | 293 | 1,219 | 1.396 | 1,570,200.2 |
| 0.1 / 0.1 / 0.1 | B: DATA learned | 399 | 7,635 | 312 | 1,054 | 1.344 | 1,629,543.2 |
| 0.1 / 0.1 / 0.1 | C: both learned | 574 | 9,278 | 329 | 1,515 | 1.435 | 1,585,809.4 |
| 0.5 / 0.1 / 0.1 | A: HELLO/DATA fixed | 298 | 10,034 | 354 | 1,231 | 1.485 | 1,616,678.9 |
| 0.5 / 0.1 / 0.1 | B: DATA learned | 296 | 6,387 | 313 | 733 | 1.475 | 1,522,267.2 |
| 0.5 / 0.1 / 0.1 | C: both learned | 606 | 9,198 | 368 | 1,059 | 1.439 | 1,461,809.0 |
| 0.5 / 0.5 / 0.1 | A: HELLO/DATA fixed | 296 | 10,224 | 361 | 1,222 | 1.486 | 1,614,354.6 |
| 0.5 / 0.5 / 0.1 | B: DATA learned | 295 | 6,531 | 303 | 721 | 1.470 | 1,522,178.0 |
| 0.5 / 0.5 / 0.1 | C: both learned | 597 | 9,164 | 380 | 1,066 | 1.462 | 1,462,659.2 |
| 0.5 / 0.5 / 0.5 | A: HELLO/DATA fixed | 287 | 10,022 | 298 | 1,154 | 4.314 | 1,614,155.6 |
| 0.5 / 0.5 / 0.5 | B: DATA learned | 295 | 6,530 | 271 | 619 | 4.278 | 1,523,647.8 |
| 0.5 / 0.5 / 0.5 | C: both learned | 596 | 9,071 | 321 | 991 | 4.247 | 1,464,766.7 |

Source JSON: `reports/v373_final_gcs_ack_110B90D_4seeds_40steps.json`.

**T2 vs T3: change ONLY ACK power while keeping GCS HELLO500 and policy class/RF caps identical.**

| Policy | Retry T2 → T3 | Δ retries | ACK PHY failures T2 → T3 | GCS DATA T2 → T3 |
|---|---:|---:|---:|---:|
| A: HELLO/DATA fixed | 1,222 → 1,154 | -5.56% | 361 → 298 | 296 → 287 |
| B: DATA learned | 721 → 619 | -14.15% | 303 → 271 | 295 → 295 |
| C: both learned | 1,066 → 991 | -7.04% | 380 → 321 | 597 → 596 |

## Direct controlled marginal link counterexample

With a single 0.5W DATA packet over the SAME low-gain symmetric two-node radio link, DATA reaches the receiver in both experiments. With ACK **100mW**, the trace has **0 ACK successes / 2 ACK PHY failures / 3 DATA retries**; with ACK **500mW**, the trace has **1 ACK success / 0 ACK PHY failures / 0 retries**. Verified on real Warp packet events with unchanged gain/noise. Strengthening ACK can prevent unnecessary retransmissions, but stronger ACKs can also increase interference.

## Physical battery-depletion trials with real moving PHY/MAC transmissions

These are controlled **orbit motion**, not learned MATD3 rollout. Six UAVs start with 220000 J EACH, follow same ~3m/s target velocity/orbit and select valid DSDV one-hop receivers; they actually TX HELLO, DATA and receive ACK. Mission horizon is extended from1000 to1800 and energy-full-step reserve is disabled only in this test to see physical zero. GCS HELLO and ACK are independent controlled variables.

| HELLO | UAV H/D cap W | GCS HELLO W | ACK W | Steps to battery zero | DATA delivered GCS | Retry | ACK PHY fails | ACK TX DC J (six UAVs) | Battery after1000s for UAV0 J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 90B | 0.1 | 0.1 | 0.1 | 1,274 | 7,638 | 1,192 | 1,032 | 1.042 | 47,243.062 |
| 90B | 0.5 | 0.1 | 0.1 | 1,274 | 7,638 | 1,235 | 1,054 | 1.044 | 47,240.422 |
| 90B | 0.5 | 0.5 | 0.1 | 1,274 | 7,638 | 1,257 | 1,068 | 1.045 | 47,240.426 |
| 90B | 0.5 | 0.5 | 0.5 | 1,274 | 7,638 | 1,181 | 997 | 3.110 | 47,240.188 |
| 110B | 0.1 | 0.1 | 0.1 | 1,274 | 7,638 | 1,203 | 1,067 | 1.045 | 47,242.879 |
| 110B | 0.5 | 0.1 | 0.1 | 1,274 | 7,638 | 1,181 | 1,000 | 1.038 | 47,239.914 |
| 110B | 0.5 | 0.5 | 0.1 | 1,274 | 7,638 | 1,181 | 1,000 | 1.038 | 47,239.914 |
| 110B | 0.5 | 0.5 | 0.5 | 1,274 | 7,638 | 1,170 | 1,019 | 3.122 | 47,239.637 |

All 8 conditions deplete at **step 1274** for this precise orbit and 1s simulator time resolution. At cap500/GCSHELLO500, raising ACK from0.1W to0.5W adds ~2.07-2.08J to total six-UAV ACK PA consumption over this orbit. By 1000s, UAV0 loses an additional 0.238J (HELLO90) or 0.277J (HELLO110). This is tiny compared with 220000J per UAV battery, and initial propulsion dominates (>99% of each UAV energy). **Do not interpret all BATTERY differences across independently learned policies as caused by ACK power; those policies fly different paths.**

## Test and SELF-REVIEW checklist

- PHY reverse link: .5W ACK improves one weak link while .1W ACK does not; realistic DATA reachability is the same in the test.
- ACK self-interference: with only one ACK on channel, interference after subtracting its own .5W contribution is zero (within numerical tolerance), not .4W times channel gain.
- Queued E2E ACK must transmit at .5W independent of learned DATA power; tested packet frame sample.
- ACK PA energy is based on actual on-air ACK microseconds, including source independent hop ACK; verified Kahan-compensated battery debit of 0.00024J for one 120us ACK.
- GCS HELLO at0.5W is set before the initial 600ms warmup and before subsequent TX; preserving original GCS0.1W defaults.
- No oracle link; actor continues to use DSDV one-hop and local received signals.
- Legacy ACK100 path preserves full V372 numerical results in 192 comparisons.

**Remaining limits:** No UavNetSim byte-accurate DSDV HELLO serializer; ACK500 and GCSHELLO500 are *research extensions*, not byte-for-byte UavNetSim defaults. Both hop ACK and app E2E ACK are increased together: this does NOT isolate which ACK layer caused each delta (a further per-type ablation would need separate controls and airtime counters). ACK was fixed, not learned. GCS is powered separately from UAV batteries; PA counts exclude its RF power, but its interference is included. Source DSDV allows independent same-radio ACK sidecars concurrent with main frames (UavNetSim model), not physical single-radio half-duplex fidelity. 1s moving PHY is snapshot-based, not exact continuous-event UavNetSim parity; CUDA world not validated. Training pilots are not converged, need 20k episodes, independent holdout tests and error bars for scientific claims.

## Reproduce

```bash
cd /home/aduy/Downloads/UAV_NETWORK_V373_ACK_POWER_ABLATION_20261209
P=/home/aduy/Documents/NCKH/uav_network/.venv/bin/python
$P scripts/gpu/compare_ack_ablations_v373.py --hello-frame-bytes 90 --actor-obs-mode nopeer60 --seeds 44 55 66 77 --envs 4 --steps 40 --max-events-per-step 16384 --output /tmp/v373_repeat90.json
$P scripts/gpu/compare_ack_ablations_v373.py --hello-frame-bytes 110 --actor-obs-mode compact90 --seeds 44 55 66 77 --envs 4 --steps 40 --max-events-per-step 16384 --output /tmp/v373_repeat110.json
$P scripts/gpu/compare_ack_moving_endurance_v373.py --frame-bytes 90 --seed 44 --steps 1800 --output /tmp/v373_endurance90.json
$P scripts/gpu/compare_ack_moving_endurance_v373.py --frame-bytes 110 --seed 44 --steps 1800 --output /tmp/v373_endurance110.json
```

No GitHub push or Clore GPU parity is implied by these local CPU tests.
