# V177 — W&B Metrics & Parameter Counts, grounded against UAV research

## Evidence: literature gần scenario V157
- Zhang et al., IEEE Transactions on Intelligent Vehicles 2024, DOI accessible via https://ieeexplore.ieee.org/document/10388472 : Dempster–Shafer (DS) static-target search. Figure 10 reports mean episodic reward, average targets found, uncertainty, collisions; Figure 5 target discovery rate. IEEE T-IV is Q1 (SJR/AI category 2024).
- Zhang et al., Drones 2024 8(8),393, https://doi.org/10.3390/drones8080393 : static targets and limited communication, four reported metrics: episodic reward, uncertainty, collisions, targets found. Drones Q1 Remote Sensing 2024.
- Yanmaz, Balanji, Güven, IEEE Transactions on Vehicular Technology 2024 73(7), https://doi.org/10.1109/TVT.2024.3363840 : multi-target search + GCS, total area-coverage/search time, percentage connectivity of UAVs and targets to GCS. IEEE TVT Q1 2024.
- Güven & Yanmaz, Ad Hoc Networks 2024 160:103520, https://doi.org/10.1016/j.adhoc.2024.103520 : joint area coverage time and connectivity optimization; percentage GCS connectivity and maximum consecutive GCS disconnection duration. Ad Hoc Networks Q1 2024.
- Xue et al., Electronics 2026 15(9):1875, https://doi.org/10.3390/electronics15091875 : close DS+AoI, 3 UAV 15 targets H300; reported average episodic reward, success rate (target threshold D), episode length, targets found. Electronics JCR/SJR Q2 in 2025; DO NOT call Q1 or assume success means all 15 GCS-delivered.
- Zhou et al., UavNetSim-v1, https://arxiv.org/abs/2507.09852 : five network simulator metrics are DATA packet delivery ratio, mean E2E delay, successful data throughput, routing control overhead per delivered data packet, intermediate UAV hop count. Not a Q1 journal paper.
- Ni et al., IEEE Access 2020, Improved Potential Game Theory Based Cooperative Search: area/interest coverage progression, time/iterations, utility versus time; not a direct mission GCS-delivery comparator.

## Recommended dashboard — no more than 12 primary outcome graphs
A. Mission essentials:
1. GCS target delivery (%) = 100 × correctly GCS-confirmed targets / 15. Bigger is better. CURRENT.
2. Full15 mission success (%) = 100 × episodes with all 15 correctly GCS-delivered / episodes. Bigger better; CURRENT.
3. False-confirmed GCS cells per episode. Smaller better; CURRENT.
4. GCS delivered legal-cell coverage (%) and team legal-cell coverage (%). Larger better. Compare the gap; CURRENT.
5. Battery remaining at completed episode end (%). Better conditional on equal delivery; CURRENT.
6. Safety failed rate (%) and shield intervention rate. Smaller better. CURRENT.
7. Evaluation return IQM, median, mean/std. Better when mission is good; CURRENT.
8. Correct local target discovery (%) and DS belief ignorance m(Theta). Not currently instrumented; these distinguish sensing from networking and follow Zhang Q1.

B. Communications metrics to instrument later, not silently claim present:
9. DATA packet PDR = unique DATA delivered / unique DATA generated, explicit packet identity; E2E latency P50/P95 in simulation seconds.
10. GCS connectivity time (%) and max consecutive disconnection time(s), from link/reachability history. Source Yanmaz Q1.
11. Successful payload throughput kbps and routing overhead (only when proper packet counters/timestamps exist).
12. Information freshness/AoI at GCS, if update generation timestamps and last successful update are tracked, not an alias for E2E delay.

C. Diagnostics, low-priority charts, model sizing:
Optimizer actor/critic loss, MASAC alpha, action saturation (MATD3; NOT instrumented), updates, resource CPU/GPU, per-run maximum VRAM and process RAM; static model parameter counts belong in W&B Summary, NOT a line plot. Model parameter numbers are counted by PyTorch from frozen actors/critics, not estimated.

## What V177 adds without modifying RL or Warp
TRAIN JSONL based exclusively on previously collected CompletedEpisodeTracker:
- train/team_coverage_legal_pct_mean
- train/gcs_delivered_coverage_pct_mean
- train/gcs_delivered_coverage_legal_pct_mean
- train/false_confirmed_cells_mean
- train/full15_success_rate
- train/safety_failed_rate

TRAIN existing V176 includes episode return, delivery %, coverage %, battery-end %; validation/test existing 11 statistics each mean/iqm/std/median; Val100 every Actor100 snapshot on paired scenario seed bank, Test1000 once on best checkpoint.

Model parameter counts (6 UAV, obs 553, critic state 3318, XY2, hidden 256x256):
| Group | MATD3 | MASAC |
|---|---:|---:|
| Actor / UAV | 208130 | 208644 |
| Actor team | 1248780 | 1251864 |
| Online critics Q1 + Q2 | 11025420 | 11025420 |
| Entropy alpha parameters | 0 | 6 |
| Trainable total | 12274200 | 12277290 |
| Frozen target model copies | 12274200 | 11025420 |
| Total instantiated including target copies | 24548400 | 23302710 |

Actor-only checkpoint contains actor weights and metadata only; total parameter counts exclude optimizer/replay/activation/virtual-memory buffers.
V177 writes model parameters to an atomic sidecar before training, mirrors them to W&B Run Summary promptly, validates final result consistency.

## Reproducible experimental comparison
- Do not compare absolute reward with V9 (35 targets/H1500/3D) or Xue (3 UAV/H300) against V157.
- Evaluate MATD3/MASAC on the same seed bank, same horizon, action space and bandwidth/PHY, 3–5 independent TRAINING seeds when feasible.
- Choose best using ONLY Val100; Test1000 is held-out one-shot.
- Use episode return IQM + bootstrap uncertainty, but prioritize application mission outcomes and compare energy/safety as trade-offs.
- If all full15 successes = 0 and episode lengths nearly always H1000, display delivered-target percentages and delivered coverage, rather than interpreting length or reward alone.
- Do not label gcs_delivery_pct as packet PDR, coverage as target discovery or DS ignorance as entropy without definitions.

Technical sources:
https://ieeexplore.ieee.org/document/10388472
https://www.mdpi.com/2504-446X/8/8/393
https://doi.org/10.1109/TVT.2024.3363840
https://doi.org/10.1016/j.adhoc.2024.103520
https://www.mdpi.com/2079-9292/15/9/1875
https://arxiv.org/abs/2507.09852
https://arxiv.org/abs/2108.13264
