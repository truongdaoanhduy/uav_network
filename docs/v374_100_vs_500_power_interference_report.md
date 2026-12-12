# V374: RF 0.1 W vs 0.5 W — paired flight/traffic/CCA/NLoS test

Date: 2026-12-10. Source: independent V374 branch from V373 commit da49ad7. Executed on CPU Warp (not field hardware, not CUDA parity).

## Controls and scientific interpretation

- Each paired seed uses the same UAV start geometry, flight controller, 1-second timestep and exact trajectory (checked SHA-256 every step). The GCS-only mode requests GCS on the same 6 requests/second schedule; admission/offered packets can differ when neighbor discovery changes.
- Both RF arms set **ALL FOUR**: six UAV HELLO, six UAV DATA, hop ACK and application ACK, AND GCS HELLO to either 0.1 W or 0.5 W. ACK is fixed, not learned; data/header size unchanged.
- Four world seeds: 44,55,66,77; 240 steps per seed. Two packet sizes: HELLO90/HELLO110. Two routing policies: gcs_only and gcs_else_peer. Motion: orbit near GCS or radial outward. No 20K training. All cases used same 16,384 MAC-event budget.
- The *GCS-only* action schedule is identical across RF arms. The adaptive case uses the same decision rule (GCS if eligible else first peer) but destinations can change with observations, so it is NOT a fixed offered-packet trace.
- **PDR** here means `pdr_gcs_received / pdr_gcs_offered` (unique admitted offers); absent or unadmitted intentions are NOT included in that ratio. List request counts separately.
- `stats_drop` are MAC drop events, not `attempted - delivered` unique application drops. `sampled_radio_backoff_or_frozen` samples radio state at 1s boundaries, NOT integrated CCA busy duration. Stress script samples every 40µs, still not exact CCA integral.

## Real six-UAV flight: matched orbit near GCS

| HELLO | Routing | Power W (HELLO/DATA/ACK/GCS) | GCS DATA | Offered | PDR | Retry | Drop | PHY ACK fail | Battery J six-UAV sums |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 90 B | gcs_only | 0.1 W | 5,736 | 5,736 | 100.000% | 912 | 0 | 787 | 995,080.28 |
| 90 B | gcs_only | 0.5 W | 5,736 | 5,736 | 100.000% | 918 | 0 | 787 | 995,097.77 |
| 90 B | gcs_else_peer | 0.1 W | 5,736 | 5,736 | 100.000% | 912 | 0 | 787 | 995,080.28 |
| 90 B | gcs_else_peer | 0.5 W | 5,736 | 5,736 | 100.000% | 918 | 0 | 787 | 995,097.77 |
| 110 B | gcs_only | 0.1 W | 5,736 | 5,736 | 100.000% | 900 | 0 | 795 | 995,081.36 |
| 110 B | gcs_only | 0.5 W | 5,736 | 5,736 | 100.000% | 944 | 0 | 829 | 995,100.70 |
| 110 B | gcs_else_peer | 0.1 W | 5,736 | 5,736 | 100.000% | 900 | 0 | 795 | 995,081.36 |
| 110 B | gcs_else_peer | 0.5 W | 5,736 | 5,736 | 100.000% | 944 | 0 | 829 | 995,100.70 |

Near-GCS orbit: all 5,760 direct UAV-GCS radio-pair timesteps were already above noise-only SNR threshold at 100mW. The adaptive mask always picked GCS in this run, so results duplicate GCS-only; no actual multi-hop traffic was exercised. Same motion verified by trajectory hash, and PDR was 100% of network-offered DATA. Radio changes increase battery use but do not boost delivery.

## Real six-UAV flight: radial outward from GCS, same motion

| HELLO | Routing | RF power | GCS DATA | Offered | PDR | Retry | Drop | ACK fail | Backoff/frozen (1s snapshots) | Battery J |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 90 B | gcs_only | 0.1 W | 3,463 | 3,477 | 99.597% | 2,538 | 28 | 475 | 3,506 | 995,080.83 |
| 90 B | gcs_only | 0.5 W | 3,488 | 3,502 | 99.600% | 2,542 | 28 | 437 | 3,625 | 995,100.89 |
| 90 B | gcs_else_peer | 0.1 W | 3,394 | 3,421 | 99.211% | 3,701 | 73 | 675 | 2,344 | 995,083.16 |
| 90 B | gcs_else_peer | 0.5 W | 3,423 | 3,446 | 99.333% | 3,581 | 72 | 608 | 2,664 | 995,108.94 |
| 110 B | gcs_only | 0.1 W | 3,482 | 3,495 | 99.628% | 2,579 | 16 | 447 | 3,344 | 995,082.11 |
| 110 B | gcs_only | 0.5 W | 3,496 | 3,509 | 99.630% | 2,550 | 20 | 455 | 3,542 | 995,104.62 |
| 110 B | gcs_else_peer | 0.1 W | 3,394 | 3,420 | 99.240% | 3,726 | 82 | 654 | 2,393 | 995,084.31 |
| 110 B | gcs_else_peer | 0.5 W | 3,398 | 3,429 | 99.096% | 3,570 | 81 | 646 | 2,662 | 995,112.95 |

For each fixed-action radial pair, raw schedule of 5,760 GCS requests is identical but route/dirty-mask admissions differ. In adaptive-peer runs, the offered request choices are endogenous. The *measured positions and motion command hashes* match across powers; battery changes therefore largely reflect radio, not different flight distances. Energy share propulsion/avionics ~99.88% here.

## Controlled packet-level interference, CCA and NLoS stress

20 independent source MAC seeds, two simultaneously queued source DATA frames directed to one GCS, same fixed channel-gain matrix per pair. 10ms simulation / 40µs tick. Real Warp CSMA/CA, ACK and retransmission; no UAV movement in this microbenchmark. All four RF types share the same 0.1/0.5 W within each arm.

| Fixed-gain scenario | Power | DATA received / 40 queued | Retry | MAC drops | ACK failed | Backoff samples (40µs) | Frozen samples (40µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| strong_overlapping | 0.1 W | 40/40 | 2 | 0 | 0 | 614 | 240 |
| strong_overlapping | 0.5 W | 40/40 | 2 | 0 | 0 | 614 | 240 |
| cca_transition | 0.1 W | 40/40 | 20 | 0 | 0 | 237 | 48 |
| cca_transition | 0.5 W | 40/40 | 2 | 0 | 0 | 614 | 240 |
| hidden_terminals | 0.1 W | 40/40 | 20 | 0 | 0 | 237 | 48 |
| hidden_terminals | 0.5 W | 40/40 | 20 | 0 | 0 | 237 | 48 |
| nlos_100m_weak | 0.1 W | 0/40 | 168 | 8 | 0 | 0 | 0 |
| nlos_100m_weak | 0.5 W | 37/40 | 67 | 1 | 13 | 0 | 0 |
| nlos_120m_weak | 0.1 W | 0/40 | 168 | 8 | 0 | 0 | 0 |
| nlos_120m_weak | 0.5 W | 36/40 | 69 | 1 | 12 | 0 | 0 |
| nlos_150m_weak | 0.1 W | 0/40 | 168 | 8 | 0 | 0 | 0 |
| nlos_150m_weak | 0.5 W | 0/40 | 168 | 8 | 0 | 0 | 0 |
| nlos_200m_weak | 0.1 W | 0/40 | 168 | 8 | 0 | 0 | 0 |
| nlos_200m_weak | 0.5 W | 0/40 | 168 | 8 | 0 | 0 | 0 |

The 40 queued packets are observed over a **10ms cutoff**. A packet missing at 10ms is not automatically permanently lost; distinguish MAC drops, retries, queue latency and bounded-time delivery. The NLoS gain uses UavNetSim A2A urban model (n=3, +12dB).

In `cca_transition`, gain between source UAVs is 2e-11: their mutual sensed carrier at 0.1W is 2e-12W (below -82dBm threshold 6.3096e-12W) but at 0.5W it is 1e-11W (above threshold). Backoff/frozen samples increase, retries decrease: higher power makes sources defer rather than collide. In `hidden_terminals`, inter-UAV gain is zero at all powers, so scaling both powers cannot fix the hidden-node relation.
Noise-only NLoS range is roughly 71m at 0.1W and121m at 0.5W for SINR threshold6dB, but concurrent traffic lowers range. NLoS at150/200m remains not delivered at both power levels in this bounded test; 0.5W is not a universal cure.

## Critical limitations and recommendation

1. No exact event-integrated CCA busy time or per-packet collision cause trace was produced. Backoff snapshots/counters are evidence of contention but not causally sufficient proof of exactly which interference source caused a lost delivery.
2. PHY success is based mainly on deterministic SINR threshold with UavNetSim A2A path gain (not calibrated fading/BER hardware). UAV blackout has zero channel gain, so increasing power cannot cross a binary block.
3. Scenario near GCS has PDR100% at100mW and low DATA load; not a test of near-capacity saturated CSMA/CA. Radial motion supplies weaker links, but 4 seeds×240s cannot establish statistical superiority of 0.5W.
4. When both desired DATA and interfering transmissions increase power5x, SINR may remain near constant in interference-limited links. Increasing ACK similarly can improve reverse channel while making competing receivers see a stronger interferer.
5. Keep fair controls: baseline HELLO/DATA/ACK/GCS HELLO=0.1W versus all four=0.5W. For learned-power studies, a *shared ceiling* does not imply all actions transmit at that ceiling. Report selected powers separately.
6. Additional tests needed for research conclusions: higher DATA arrival rate, multiple co-channel sources on moving trajectories, separate CCA busy microsecond counters, per-packet SINR and reason for drop, varying buildings/blackout seeds, then trained MATD3 held-out evaluation.

## Files and reproduction

- `reports/v374_real_flight_100vs500_4seed_240step.json`
- `reports/v374_radial_100vs500_4seed_240step.json`
- `reports/v374_mac_stress_20seed_100vs500_full_nlos.json`
- `scripts/gpu/compare_rf_controlled_v374.py`
- `scripts/gpu/compare_rf_mac_stress_v374.py`
- `tests/test_v374_power_comparison.py`

```bash
cd /home/aduy/Downloads/UAV_NETWORK_V374_RF_100_VS_500_CONTROLLED_20261210
P=/home/aduy/Documents/NCKH/uav_network/.venv/bin/python
$P scripts/gpu/compare_rf_controlled_v374.py --seeds 44 55 66 77 --steps 240 --frames 90 110 --motion radial --selections gcs_only gcs_else_peer --output /tmp/v374_radial_again.json
$P scripts/gpu/compare_rf_mac_stress_v374.py --output /tmp/v374_stress_again.json
$P -m pytest -q tests/test_v374_power_comparison.py
```
