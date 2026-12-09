# V372 — Six RF power configurations while UAVs fly and exchange real DATA

**2026-12-09; CPU Warp world and CPU MATD3 learner; separate opt-in V372 branch.**
## Exactly three controls at both common RF ceilings

| Mode | HELLO | DATA | XY / recipient |
|---|---|---|---|
| A: both fixed | Fixed at cap 0.1 or 0.5 W | Fixed at SAME cap | Both trained |
| B: DATA learned | Fixed HELLO at cap 0.1 or 0.5 W | Learned 0.025 W ... cap | Both trained |
| C: both learned | Learned 0.025 W ... cap | Learned 0.025 W ... SAME cap | Both trained |

All three use the original 802.11b/DSDV HELLO schedule, PHY/MAC ACK at 0.1 W, decoded local recipient masks and actual DS evidence. No ability to switch off HELLO. Same initial random seed/geometry per group; policies may produce different trajectories and offered load. Fixed-both is a real trained policy (XY and recipient); NOT a frozen random actor.

**IMPORTANT**: existing V371/V370 default `fixed_hello_learn_data` sets HELLO to0.1 W even if DATA cap0.5 W; V372 calls the same mode with `fixed_hello_w_override=cap` to make HELLO 0.5 W in the 0.5 W group without changing the legacy default. Fixed-both sets both powers to cap. Learner continuously maps radio tanh head to the cap; all actor/critic/target and warmup radio values are physically consistent. Initial HELLO warmup before first decision is still 100mW in every group (shared initial condition).

## Six-group ablation for each peer-observation architecture

4 seeds (44,55,66,77) ×4 worlds ×40 steps PER arm; 152 MATD3 updates aggregated over 4 seeds per arm. Six arms per architecture; two architectures =12 independent training pilots. 6 UAVs/world. This is **NOT 20,000 episodes and NOT held-out performance**. CPU-only world + CPU learner; no policy convergence or model parity claims.

### HELLO90 + Actor60 (DSDV one-hop / no peer pose)

| Cap | MATD3 action mode | HELLO set avg W | DATA set avg W | GCS DATA delivered | New GCS evidence | Retries | Flight energy % | RX+IDLE % | HELLO TX % | DATA TX % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 W | A: both fixed | 0.1000 | 0.1000 | 372 | 8,232 | 944 | 99.94864% | 0.05081% | 0.000226% | 0.000238% |
| 0.1 W | B: HELLO fixed, DATA learned | 0.1000 | 0.0633 | 590 | 7,571 | 1,086 | 99.95058% | 0.04895% | 0.000215% | 0.000179% |
| 0.1 W | C: both learned | 0.0625 | 0.0627 | 599 | 9,049 | 1,306 | 99.94910% | 0.05041% | 0.000180% | 0.000226% |
| 0.5 W | A: both fixed | 0.5000 | 0.5000 | 446 | 8,798 | 1,047 | 99.94657% | 0.05185% | 0.000687% | 0.000801% |
| 0.5 W | B: HELLO fixed, DATA learned | 0.5000 | 0.2728 | 546 | 8,607 | 978 | 99.94548% | 0.05326% | 0.000676% | 0.000478% |
| 0.5 W | C: both learned | 0.2670 | 0.2641 | 524 | 8,820 | 914 | 99.94330% | 0.05566% | 0.000455% | 0.000481% |

Raw evidence: `reports/v372_six_arm_90B60D_4seeds_40steps_20261209.json`.

### HELLO110 + Actor90 (decoded peer pose/velocity)

| Cap | MATD3 action mode | HELLO set avg W | DATA set avg W | GCS DATA delivered | New GCS evidence | Retries | Flight energy % | RX+IDLE % | HELLO TX % | DATA TX % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 W | A: both fixed | 0.1000 | 0.1000 | 367 | 9,710 | 1,219 | 99.95050% | 0.04885% | 0.000284% | 0.000271% |
| 0.1 W | B: HELLO fixed, DATA learned | 0.1000 | 0.0622 | 399 | 7,635 | 1,054 | 99.95239% | 0.04709% | 0.000243% | 0.000190% |
| 0.1 W | C: both learned | 0.0624 | 0.0624 | 574 | 9,278 | 1,515 | 99.95108% | 0.04837% | 0.000211% | 0.000247% |
| 0.5 W | A: both fixed | 0.5000 | 0.5000 | 298 | 10,034 | 1,231 | 99.95081% | 0.04745% | 0.000824% | 0.000821% |
| 0.5 W | B: HELLO fixed, DATA learned | 0.5000 | 0.2596 | 296 | 6,387 | 733 | 99.94836% | 0.05042% | 0.000732% | 0.000390% |
| 0.5 W | C: both learned | 0.2595 | 0.2606 | 606 | 9,198 | 1,059 | 99.94640% | 0.05248% | 0.000492% | 0.000522% |

Raw evidence: `reports/v372_six_arm_110B90D_4seeds_40steps_20261209.json`.

## Independent actual flight + network-to-battery-empty control experiment

Not a policy-learning benchmark. Six UAVs commanded to orbit using a 3 m/s target velocity and local velocity feedback, while packet destination decisions use ONLY valid observed DSDV one-hop mask with preference GCS. HELLO and DATA are both fixed at 0.1 or 0.5 W; all six physically fly, send periodic HELLO and successful DATA, TX/receive/idle through Warp MAC/PHY. Same seed44 and orbit across power cases; no oracle peer geometry. Extend ONLY this test horizon from1000 to1800 and temporarily disable full-step battery reserve so 220 kJ/UAV is actually drained to zero; not a normal mission config. No checkpoint or RL policy loaded.

| HELLO | HELLO/DATA | Battery zero (1s steps) | Successful GCS DATA | Total UAV distance (6 UAVs) | At step1000, per-UAV battery J | Additional HELLO+DATA RF joules vs 100mW over matched airtime |
|---|---|---:|---:|---:|---:|---:|
| 90B | 0.1 W each | 1,274 | 7,638 | 22,932 m | 47,243.06 | 0.0000 J per 6 UAVs |
| 90B | 0.5 W each | 1,274 | 7,638 | 22,932 m | 47,240.42 | 21.1879 J per 6 UAVs |
| 110B | 0.1 W each | 1,274 | 7,638 | 22,932 m | 47,242.88 | 0.0000 J per 6 UAVs |
| 110B | 0.5 W each | 1,274 | 7,638 | 22,932 m | 47,239.91 | 23.6333 J per 6 UAVs |

For HELLO90 data/flight-to-empty source per six UAVs at 100mW: propulsion+avionics ~1,318,460J; RX+IDLE 1,528.32J; HELLO TX 5.49J; DATA TX 5.11J; other TX+ACK 1.04J. Total six batteries=1,320,000J. Increasing BOTH HELLO and DATA to 0.5W at the same traffic trace adds ~21.19J for the team = 0.001605% of initial battery. HELLO110 increases airtime; estimated extra=23.63J =0.001790%.

At seed44, 0.1W and 0.5W each delivered 7638 DATA frames to GCS in this specific orbit. This only shows no added delivery benefit in this already-connected orbit, not that 0.5W is never beneficial around buildings, blackout, congestion or longer hops.

## Correct battery accounting

Power amp DC during actual TX airtime: `P_DC=0.5+P_RF/0.2` W. Thus 100mW RF draws 1W DC on actual TX, while 500mW RF draws3W DC on actual TX. Difference **+2W while transmitting**, not continuously. Real measured TX air periods are sub-percent fractions. Other battery drains are calculated from real net radio RX+IDLE energy and residual battery delta (motion+avionics). Components from each pre/post 1-second battery step, before any reset, are:
`HELLO_TX_J=hello_airtime*1W+hello_extra_energy_j`; `DATA_TX_J=data_airtime*1W+data_extra_energy_j`; `ACK_OTHER_TX_J=(all_airtime-HELLO_airtime-DATA_airtime)*1W`; `RX_IDLE_J=radio_listen_energy_j`; `FLIGHT_J=measured_battery_drain-sum(radio_parts)`. V371 1000-step regular scenario may auto-retire the UAV with ~804.638J full-step energy reserve; the orbit-to-empty diagnostic explicitly disables that reserve and extends horizon, only for independent battery measurement.

**Caveat about energy split**: `FLIGHT_J` is battery residual and can include energy accounting differences/retirement artifacts; ablation pilots are far from battery exhaustion, and the independent 3m/s orbit reproduces expected Zeng propulsion. If a policy crashes/terminates earlier and auto-resets, total battery and distance reflect the rollouts under that policy, not a matched fixed trajectory. Do not infer that changing RF from0.1W to0.5W causes the often much larger total flight energy changes between the independently learned policies.

## Exact commands

```bash
cd /home/aduy/Downloads/UAV_NETWORK_V372_SIX_WAY_POWER_FLIGHT_20261209
P=/home/aduy/Documents/NCKH/uav_network/.venv/bin/python
# all six training modes, HELLO90/Actor60
$P scripts/gpu/compare_rf_six_arm_v372.py --hello-frame-bytes 90 --actor-obs-mode nopeer60 --seeds 44 55 66 77 --envs 4 --steps 40 --output /tmp/v372_fresh_90.json
# same all six, HELLO110/Actor90
$P scripts/gpu/compare_rf_six_arm_v372.py --hello-frame-bytes 110 --actor-obs-mode compact90 --seeds 44 55 66 77 --envs 4 --steps 40 --output /tmp/v372_fresh_110.json
# controlled real flight to physical battery zero with both RF powers
$P scripts/gpu/moving_network_endurance_v372.py --frame-bytes 90 --seed 44 --steps 1800 --output /tmp/v372_fresh_endurance90.json
```

## Unresolved / scientific warnings

1. **No convergence**: 40steps and152 updates sum over seeds are short functional pilots; a 20k episode comparison and independent deterministic test worlds are needed before choosing a winner.
2. **Power-dependent data**: 0.5W boosts both desired signal and interference, can change neighbor discovery and reliability. Receiver ACKs and other control power remain fixed 0.1W by existing network model, so RF link symmetry is not guaranteed.
3. **HELLO packet byte fidelity**: UavNetSim DSDV dynamic Python routing entries do not have verified 32B wire codec. 90B/110B are current airtime assumptions, not confirmed real link-layer serialized packets.
4. **PHY moving parity**: current 1-second MAC-time physics is not event-perfect UavNetSim moving-PHY parity, so real flight and real DATA are internal simulator measurements, not field-proven measurements.
5. **Battery model**: 220kJ is parameterized per UAV; 0.5W is RF transmitted, not total radio platform current. No real hardware calibration. Orbit test avoids full-step reserve only to truly exhaust the modeled battery.
6. **Unchanged source branches**: V367-V371 remain unaffected. V372 is an opt-in new Git branch. 90B/Actor60 is minimal and 110B/Actor90 keeps pose/velocity telemetry. ACK power still fixed.
7. **Fairness**: all controls share a max RF ceiling *within* each 3-arm group, but average chosen powers and flight paths are intentionally not forced to match. The separately controlled orbit isolates power draw under a comparable flight path.
