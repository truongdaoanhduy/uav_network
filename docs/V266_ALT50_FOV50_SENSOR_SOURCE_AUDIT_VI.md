# V266 — Active 50 m UAV altitude, 50 m sensing radius

This profile is a **new** scenario derived from frozen V254; V254 remains untouched. The only semantic setting changed relative to V254 is `uav_alt_m: 100.0` → `50.0`. The fixed `fov_radius_m: 50.0` remains unchanged, matching a nadir-facing circular conical sensor with 45° half angle on level ground: `R = h * tan(45°) = 50 m`. The code uses a circular ground footprint approximation, **not a camera calibration**.

**Current entrypoint:** `research/zhang_xue/configs/scenario_v266_energy220k_h1200_h50_r50_b20_t40_rooftop.yaml`; used by `scripts/experiments/v266_alt50_fov50/train_20k.sh` and `reproduce.sh`. Historical V255/V265 launchers remain unchanged. V254 benchmark and historical reports are not reinterpreted as evidence for V266.

**Scientific limits:** 20 buildings remain 110 m high; at UAV 50 m they rise 60 m above the flight plane. This changes 3D obstacle occlusion, rooftop diffraction and RF link distributions relative to the V254 altitude 100 m scenario, and requires fresh baseline data. `Pd=0.90`, `Pf=0.10` are assumed constant sensor Bernoulli operating points; the evidence cited for their use in UAV search is not an experimental camera validation at 50 m. FoV will **not** automatically scale at other altitudes: the current GPU kernel has a hardcoded 50 m radius, enforced by preflight validation. Do not change altitude/FoV independently without updating CPU/GPU and regression tests.

**Reference distinction:** 2014 Khan/Yanmaz/Rinner ICRA searches with `p=0.9, q=0.1` as sensor assumptions but does not calibrate an optical camera at 50 m. Liu et al., Drones 2024, reports (0.9,0.1) at abstract low altitude level 1, not a value of 50 m. DDQN-SAC cognitive radio 2024 at H=50m specifies spectrum *signal* sensing target probability 0.9 / allowable false alarm 0.1; not optical ground-target detection. See literature findings of 2026-12-05.

No long-run convergence, 20K episodes or CUDA validation is implied by this configuration change.

## Peer-reviewed source links and exact-scope audit (2026-12-05)

| Source | Supported in source | Not established |
|---|---|---|
| Khan, Yanmaz, Rinner, IEEE ICRA 2014, DOI https://doi.org/10.1109/ICRA.2014.6907308 | Multi-UAV target search with a sensor-detection probability `p=0.9` and false alarm `q=0.1` illustrative case (Table I); A* conference according to CORE2023 | Camera calibrated at 50m height |
| Liu et al., *Drones* 2024, DOI https://doi.org/10.3390/drones8080378 | Low altitude *level 1*: Pd0.90/Pf0.10 (Table 2); levels 2 and 3 have degraded rates | Level 1 corresponds to exactly 50m physical altitude |
| Zhan et al., *International Journal of Aerospace Engineering* 2024, DOI https://doi.org/10.1155/2024/5876393 | Parameter sweep in cooperative UAV target search includes Pd0.90/Pf0.10 | Explicit 50m flight altitude (the article says altitude was not considered) |
| UAV-assisted wideband cognitive radio, *EURASIP Journal on Advances in Signal Processing* 2024, DOI https://doi.org/10.1186/s13634-024-01141-3 | Section 4 has flight height H=50m; target *spectrum-sensing* Pd requirement0.90 and allowable Pf0.10 | Optical sensing of ground targets, or experimental camera TPR/FPR at 50m |

**Evidence conclusion:** No paper in this targeted search establishes all three values as jointly *validated optical ground-target detection* at h=50m; simulated 0.90/0.10 must be labeled an assumption, not calibrated camera performance.
