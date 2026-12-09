# V371 — Fair RF power ceilings and actual battery-to-depletion test

**Date**: 2026-12-09. **Provenance**: cloned V370 commit `8fc3c3e` into a separate local Ubuntu working repo. Original V367–V370 branch trees untouched. Clore unavailable; Warp CPU world and CPU MATD3 learner. NO 20,000 episode training.

## The fairness defect in V370 and fix

Previous “learned_both” allowed HELLO P_HELLO ∈ [0.025, **0.5 W**] while “fixed_hello_learn_data” used exactly **0.1 W** for HELLO. DATA could reach 0.5 W in both. This cannot isolate the benefit of learning HELLO from a five-fold difference in its RF peak power.

V371 adds optional `max_learned_power_w=0.1` / CLI `--max-learned-power-w 0.1`. Both comparison arms then share max HELLO **100mW** and max DATA **100mW**:

- A: `fixed_hello_learn_data`. Scheduled HELLO always 0.100 W, Actor learns XY2 + DATA power ∈ [0.025,0.1] W + 8-way receiver (SILENT, six UAVs, GCS).
- B: `learned_both`. Scheduled HELLO always sent but Actor learns **HELLO power ∈ [0.025,0.1] W**, DATA power ∈ [0.025,0.1] W, XY2 and same 8-way receiver.
- Equal **peak-power ceiling**, not equal average power! This is an opt-in ablation comparing a fixed 100mW policy with a lower-or-equal variable-power policy. B is allowed to use less than 100mW. Truly identical fixed 100mW HELLO in both arms would eliminate any learnable HELLO action.
- The cap is an affine, differentiable map **inside Actor policy → executed action, target smoothing and critic training**. Critic/replay still use physical power encoded in legacy normalized [-1,+1] PA coordinates. Warmup exploration also uses this mapping; data/HELLO PHYSICAL commands are runtime-checked ≤0.1W. Not an after-the-fact hard clamp.

Legacy V370 remains at default cap0.5 if no new flag, to retain previous results; V371 example configs are disabled by default. The routing control plane remains DSDV, ACK fixed to100mW. No HELLO on/off action is added, and PHY world CUDA parity is not established.

## Actual battery and PA model from code

Matched V370 mission world params (obtained directly from `make_one_hop_world_v365`):
- Battery `e_max_j=220000.0` **per UAV** = 61.111 Wh.
- `horizon=1000` world steps by default; `dt_s=1.0`.
- Altitude100m; 6 UAVs, 15 targets, 10 buildings, 3 blackouts.
- Power for stationary hovering: blade79.86 W + induced88.63W + 15W avionics = **183.49 W** per UAV (ignoring radio).
- Radio idle ≈0.2W and successful RX≈0.25W when those opt-in power coefficients are enabled.
- Actual RF PA battery model: `P_DC_TX(W) = 0.5 + P_RF(W)/0.20`. Transmitting at100mW draws1.0 W from the battery **ONLY during actual TX airtime**; 500mW draws3.0 W **ONLY during actual TX**. Differential battery rate while transmitting is **+2W**, NOT +0.4W continuous for the entire flight.
- HELLO110 at 2 Mbps takes ~440µs per packet; scheduled0.5s plus jitter.
- Real source locations: `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py`, `kernels/mission_v80_shield.py`, `kernels/radio_listen_v345.py`, `kernels/hello_power_v337.py`, `kernels/events_v67.py`.

### Actually executed 6-UAV hover-to-retirement/battery-empty test

Report: `reports/v371_hover_full_battery_hello100_vs500_20261209.json`.

Reproduced same scene seed44 and held **XY=(0,0)** + DATA recipient SILENT (no app DATA) for both HELLO power values, other radio settings identical. Extended only the horizon from1000 to1600 to run beyond normal episode duration; no resets.

| Test | HELLO100mW | HELLO500mW |
| -- | --: | --: |
| Battery after1000s | 36,309.039 J | 36,307.289 J |
| Stopping with *original* full-step energy reserve | step1195 | step1195 |
| Last nonzero battery at step1194 | 672.994J | 670.904J |
| Reserve threshold | 804.638J | 804.638J |
| With reserve intentionally disabled **only for diagnostic**, genuine physical battery zero | step1198 | step1198 |
| Cumulative additional HELLO PA energy to physical zero | 0 J | **2.10144 J** |
| Additional battery fraction (220kJ capacity) | 0 | **~0.000955%** |
| Continuous-time hover lifetime difference predicted from measured TX duty | — | **~0.0114 sec less** |

The *original* simulator does not literally use every final joule: `energy_full_step_preflight=True` retires radio/UAV at low remaining energy to avoid entering a step it cannot afford, and **sets the stored battery SoC to zero when retiring**. It does so around step1195, discarding ~671-673J of unused energy. Disabling the reserve *only in this diagnostic clone* allows testing physical battery depletion at step1198. Do not claim the production episode was flown physically to zero.

Actual measured HELLO airtime was ~**0.0008767 seconds per UAV per one-second step**, i.e. **0.0877% radio TX duty**. Thus average extra 500mW HELLO PA is `(3-1) * 0.0008767 ≈ 0.00175 W` versus ≈183.49 W propulsion/avionics. The HELLO PA incremental battery share is ~0.00095%.

### What if DATA also uses 500mW?

For the **same TX airtime trace**, per-node additional cost of changing HELLO and DATA from100mW to500mW is:

`ΔE = 2 W × (HELLO_TX_seconds + DATA_TX_seconds)`.

The shared two-policy **20-step early pilot** measured tiny DATA airtime duty:
- HELLO90/Actor60, fixed-HELLO policy: HELLO duty0.0774%, DATA duty0.0807%; maximum all-500mW counterfactual extra ~**0.0017%** of flight-power rate.
- HELLO110/Actor90, learned-HELLO policy: HELLO duty0.0940%, DATA duty0.1137%; maximum all-500mW counterfactual extra ~**0.0023%** of flight-power rate.
- These are **counterfactual same-airtime estimates**, not actual recomputed 500mW RL trajectories. If using 500mW changes neighbor discovery, traffic scheduling, retransmissions or collision rate, the trace changes and cost/performance must be remeasured.
- If **100%** of each second were DATA TX (deliberate extreme), +2W compared with 100mW RF = **~1.09% of 183.49W flight power**, an upper-bound difference. No 802.11 random-backoff realistic condition permits unqualified 100% duty assumption as an actual simulation result.

## Equal-cap pilot, no convergence claim

4 seeds ×4 CPU worlds×20 steps × each arm, 72 critic/actor learning updates aggregated per arm (18/seed). Same initial scenario seed, 90B/60D compared separately from 110B/90D.

| Scenario | Mode | GCS DATA | New GCS information | Retry | Total UAV radio energy J (TX+RX+IDLE) | Avg HELLO setting |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HELLO90 Actor60 | Fixed0.1 | 402 | 4719 | 262 | 387.211 | 0.100W |
| HELLO90 Actor60 | Learned≤0.1 | 392 | 5107 | 298 | 387.258 | 0.0618W |
| HELLO110 Actor90 | Fixed0.1 | 254 | 4569 | 246 | 387.793 | 0.100W |
| HELLO110 Actor90 | Learned≤0.1 | 292 | 5215 | 323 | 387.828 | 0.0622W |

Reports:
`reports/v371_fair100mw_hello90_actor60_4seeds_20261209.json`
`reports/v371_fair100mw_hello110_actor90_4seeds_20261209.json`

**Caveats**: mean HELLO setting is average of chosen per-UAV/per-step setpoints, *not* average radiated power during actual TX. The early-pilot policies are not converged; relative GCS delivery/reward are noisy and can change after long-horizon training. A vs B has same peak power but not same average HELLO power. Evaluation requires independent holdout worlds/seed distribution and an energy-throughput Pareto analysis.

The `radio_energy_j` experiment metric includes TX **and RX+IDLE**, not just PA TX. The total of four seeds×4 env×20 steps×six UAVs =1920 UAV-seconds; 0.2W idle accounts for ~384J by itself. Do not infer these sum metrics are per-UAV 20-minute battery totals.

## Usage

```bash
cd /home/aduy/Downloads/UAV_NETWORK_V371_FAIR_POWER_WORKING_20261209
P=/home/aduy/Documents/NCKH/uav_network/.venv/bin/python

# HELLO90 / Actor60 fair fixed HELLO policy:
$P scripts/gpu/train_one_hop_power_v365.py --hello-frame-bytes 90 --actor-obs-mode nopeer60 --power-mode fixed_hello_learn_data --max-learned-power-w 0.1 --envs 4 --steps 20

# HELLO90 / Actor60 fair learn-both policy:
$P scripts/gpu/train_one_hop_power_v365.py --hello-frame-bytes 90 --actor-obs-mode nopeer60 --power-mode learned_both --max-learned-power-w 0.1 --envs 4 --steps 20

# Compare on identical scenario parameters and seeds:
$P scripts/gpu/compare_power_fair_v371.py --hello-frame-bytes 90 --actor-obs-mode nopeer60 --seeds 44 55 66 77 --envs 4 --steps 20 --learner-device cpu --output /tmp/v371_fair_again.json

# Actual hover until diagnostic depletion:
$P scripts/gpu/endurance_power_v371.py --frame-bytes 110 --seed 44 --horizon 1600 --output /tmp/v371_battery_again.json
```

V371 example configs default `enabled=false`:
- `configs/v371_fair100mw_hello90_actor60.json`
- `configs/v371_fair100mw_hello110_actor90.json`

## SELF-REVIEW — scientific limitations

1. Peak power equal, average power different; use matched radio joule budget and deterministic evaluation for a stronger fairness experiment.
2. Only 4 seeds ×20 steps, untrained/early-training. No evidence of convergence or superiority.
3. 500mW increases PHY SNR/interference/neighbor discovery, so same-trace TX airtime counterfactual isolates energy but **not** link-quality advantage.
4. Hover-to-empty test uses stationary UAVs and SILENT app DATA; real missions fly and use substantial DATA. Forward movement can change propulsion energy nonlinearly.
5. Current UAV physical energy model is parameterized, not calibrated to a specific commercial drone radio; 0.5W is RF radiated TX, not a 0.5W full-system continuous battery draw.
6. Original V371 learned powers capped via differentiable map; legacy V370 defaults remain unchanged unless explicit flag. ACK, receiver listen power, DSDV and existing packet format remain unchanged.
7. Neither full GPU networking parity nor original UavNetSim byte-level DSDV serialization has been proven. No 20K episodes or 1M replay implemented by this pilot.
