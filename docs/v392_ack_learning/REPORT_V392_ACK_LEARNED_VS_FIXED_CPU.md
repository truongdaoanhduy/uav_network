# V392 experimental learned-ACK vs fixed-ACK (FP32, CPU Sandbox)

## Provenance and experimental contract

- Branch: `experiment/v392-learned-ack-fp32-cpu`; based on V391 HEAD `b093a48f588bb506ceaeaa7cfc3c3e668b31915b`.
- UavNetSim reference submodule: pinned `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`; untouched.
- Baseline production V336 and previously frozen V380 JSON config are **not rewritten**.
- Fixed arm (`ack_power_mode=fixed`): HELLO and DATA are learned separately within 25–100 mW; ACK at 100 mW.
- Learned arm (`ack_power_mode=learned`): same HELLO/DATA controls, plus an independent fifth continuous head for ACK RF (25–100 mW) **selected by physical ACK transmitter**, GCS ACK and GCS HELLO fixed 100 mW.
- 5th control is differentiable in Actor, target Actor, centralized twin Critic (5D), real `Warp` PHY, source ACK sidecar snapshots, interference/CCA, RX/idle and PA energy ledger, replay and checkpoint. The initial 4D implementation remains the default for fixed ACK.
- Hardware/backend: CPU-only Warp/FP32 Torch; CUDA and GPU parity not tested.
- Long paired pilot: three seeds `[44,45,46]`, eight vector worlds/arm, 200 world steps (simulation dt 1 s), batch64, transitions warmup128, 185 MATD3 optimizer updates/arm, replay4,096, HELLO82 Neighbor82, compact90 Actor, epsilon0.3, max events 16,384. Six independent training runs, same seed/profile **but different Actor output dimension/initialization**.
- Short pilot: same three seeds, four worlds, 40 steps, batch16, transitions warmup16, 37 updates, replay512. File `CPU_PAIRED_4ENVS_40STEPS_3SEEDS.json`.

## Long-pilot exact results, aggregate of three seeds

| Metric (average per run) | ACK fixed 0.1W | ACK learnable 0.025–0.1W |
|---|---:|---:|
| Chosen ACK power (W) | 0.1000 | 0.0828 |
| GCS delivered DATA (count) | 306.0 | 349.7 |
| GCS offered DATA (count) | 332.0 | 373.3 |
| GCS delivery fraction **at cutoff**, NOT matured PDR | 0.9186 | 0.9369 |
| ACK PHY success fraction | 0.9345 | 0.9104 |
| ACK PHY failures | 234.0 | 350.7 |
| MAC retransmissions | 1,630.0 | 2,117.7 |
| ACK TX electrical energy (J) | 0.9682 | 0.9394 |
| Total UAV radio electrical energy (J) | 1,929.192 | 1,929.755 |
| Total battery drain incl. flight (J) | 6,271,049.2 | 6,204,277.6 |
| Sum reward (same definition; policy trajectories differ) | -135,528.8 | -141,819.0 |
| MATD3 updates (count) | 185 | 185 |

### Per-seed long run

| Seed | Mode | GCS received/offered (cutoff) | ACK failures | Retries | ACK energy J | Selected mean ACK W | Reward |
|---|---|---|---:|---:|---:|---:|---:|
| 44 | fixed | 251/289 (86.85%) | 230 | 1873 | 1.0478 | 0.1000 | -140,238.3 |
| 44 | learned | 346/365 (94.79%) | 348 | 2091 | 0.9729 | 0.0854 | -143,922.1 |
| 45 | fixed | 331/347 (95.39%) | 258 | 1689 | 1.0361 | 0.1000 | -142,663.2 |
| 45 | learned | 352/383 (91.91%) | 363 | 2168 | 0.8816 | 0.0802 | -139,306.0 |
| 46 | fixed | 336/360 (93.33%) | 214 | 1328 | 0.8206 | 0.1000 | -123,685.0 |
| 46 | learned | 351/372 (94.35%) | 341 | 2094 | 0.9637 | 0.0826 | -142,229.0 |

## Interpretation and caveats

- The learned ACK head reduces its **chosen** ACK RF power below 100 mW, but increases PHY ACK failures and retransmissions on average; a low ACK can make a good DATA transmission look failed to the sender.
- More GCS data was received in the learned-ACK arm in the three longer pilots (average), but **these are not matched-demand isolated ACK counterfactuals**. Actor networks have different output widths and therefore different initialized weights/trajectories and sometimes generated/offered DATA count. Paired seeds match environment PRNG and prescribed budget, NOT action history.
- `gcs_delivery_fraction_at_cutoff` is not a mature 10s cohort PDR, and incomplete/waiting packets remain. Do not claim 20k episode training or global policy optimum.
- ACK electrical energy was lower in **two seeds** but higher in one; changing ACK power does not guarantee lower total RF cost or flight + RF energy. Mean chosen ACK power is **alive-action-sampled**, not an airtime-weighted mean over actual ACK frames.
- ACK head learns under team-level reward and CTDE. It may need longer training or better ACK-specific signals to learn a reliability/energy tradeoff. It is not inherently superior to fixed ACK.
- The PINNED UavNetSim has one shared 0.1 W RF power for DATA/HELLO/ACK. Learned ACK is a new ablation, not source-faithful default.

## Fault discovered and fixed during this extension

Initial RED: 4 tests failed because ACK power action/replay/World did not exist. Post-implementation GREEN: 4 PASS. During 4x40 long pilot, first learned arm failed at step11 with `V386 funded RX energy cannot exceed radio debit`. Root cause: ACK PA adjustment accumulator `ack_extra_energy_j_v392` had been accumulated across mission seconds instead of reset with `hello_extra_energy_j` / `data_extra_energy_j` in `step_v67_unfailed(clear_accumulators=True)`. Fixed in `kernels/events_v67.py`, also cleared during initial warmup in `mission_v79_reset_obs.py`. Real 4x40 learned rerun then passes; all 8x200 long pilots finish.

Other executed CPU tests: V392 4 actor/PHY integration, 3 per-slot PHY/energy, 2 checkpoint/resume, 2 physical receiver and E2E; historical focused ACK/energy/replay set 43 PASS. Further full regression/legacy CI evidence logged separately; do not describe those as PASS until exit code verified.

## CPU verification after source cleanup

- First inherited V390 broad regression on new ACK code: **1300 PASS, 74 SKIP, 20 SHA deselected, 1 FAIL**. The failure was module-size policy (new trainer 533 lines, event-kernel module 519 lines) and not a network/optimizer assertion. The original failing log is kept at `CPU_EVIDENCE/014_full_cpu_before_module_split.log`.
- Split trainer final metric assembly into `scripts/gpu/one_hop_final_metrics_v392.py` (main trainer 436 lines) and source ACK carry energy into `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_carry_energy_v392.py` (events_v67.py 488 lines). After extraction, caught and corrected a legacy DSDV-only output bug: its Neighbor82 snapshot is optional. The log `016_metrics_extract_green.log` preserves this RED failure, `019_legacy_finalizer_compat.log` the fix PASS.
- CPU parity after source cleanup: 11 metrics for each arm reproduced exactly for seed44 at 4env×40steps (log `018_refactor_metric_parity.log`).
- **FINAL broad CPU gate: 1301 PASS, 74 SKIP, 20 historic SHA deselected, 0 FAIL**, exit 0 (207.87s). See `CPU_EVIDENCE/014_full_cpu.log/.xml` and `014_full_cpu_command.json`.
- **Legacy CI: 272 PASS, 65 SKIP, 0 FAIL**, exit 0 (59.56s); see `CPU_EVIDENCE/015_legacy_ci_cpu.log/.xml` and `015_legacy_ci_command.json`.
- Historical V391 PDR regression suite: 4 PASS, 0 FAIL (`020_v391_pdr_regression.log`).
- CLI smoke: `ack_power_mode=fixed` and `learned` both produced seven real FP32 updates, 4D and 5D replay respectively; no MAC overflow. The frozen V380 JSON configuration in fixed mode reproduces seven selected V391 metrics exactly (`021_cli_{fixed,learned}.json`, `022_original_v380_unchanged.json`).
- This is a **single-agent audit and CPU tests**, not an independent research reproducibility review. No GPU run, no remote GitHub push, no claim that all 87/93 historical bug allegations are fixed.

## Practical recommendation

Keep the existing fixed ACK 100 mW as **reference/default**. New learned ACK is opt-in; compare at least medium/long CPU profiles with per-seed offered packets, actual ACK PHY success, retries, and battery costs. The 3-seed short training does not justify declaring a winner. For deployment/scientific publication, run a matched-control RF counterfactual (same DATA and HELLO trajectory) and mature PDR with >=10s offered cohorts, then full GPU parity.

## Reproduce with CPU

```bash
python scripts/gpu/train_one_hop_power_v365.py --envs 8 --steps 200 --seed 44 --batch 64 --replay-capacity 4096 --learning-starts-transitions 128 --updates-per-step 1 --hello-frame-bytes 82 --neighbor82-v377 --actor-obs-mode compact90 --power-mode learned_both --max-learned-power-w 0.1 --ack-power-mode fixed --output /tmp/v392_fixed_44.json
python scripts/gpu/train_one_hop_power_v365.py --envs 8 --steps 200 --seed 44 --batch 64 --replay-capacity 4096 --learning-starts-transitions 128 --updates-per-step 1 --hello-frame-bytes 82 --neighbor82-v377 --actor-obs-mode compact90 --power-mode learned_both --max-learned-power-w 0.1 --ack-power-mode learned --output /tmp/v392_learned_44.json
```

The code preserves FP32; do not use GPU before verifying it explicitly.
